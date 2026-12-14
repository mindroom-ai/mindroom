"""Journal fixtures for tests exercising semantic dispatch without a transport."""

from __future__ import annotations

import sqlite3
from contextlib import closing, contextmanager
from typing import TYPE_CHECKING, cast

from mindroom import reply_lifecycle as rl
from mindroom.event_journal import journal
from mindroom.event_journal.models import EventClass, EventKind, InboundEvent, RoomMembershipPosition
from mindroom.event_journal.outbox import RUN_SUCCEEDED_RESULT_KEY
from mindroom.event_journal.replies import PreparedReplyRow, ReplyRowRequest
from mindroom.event_journal.schema import SQLITE_DIALECT, render, schema_statements
from mindroom.matrix.journal_ingress import _inbound_event, _projected_event
from mindroom.response_sources import EligiblePrompt, ResponseSources

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping, Sequence
    from pathlib import Path

    import nio

    from mindroom.event_journal.backend import Transaction
    from mindroom.event_journal.history_recovery import RoomHistoryRecovery
    from mindroom.event_journal.store import PrincipalStore
    from mindroom.journal_dispatch import JournalDispatcher


async def admit_dispatch_event(
    dispatcher: JournalDispatcher,
    room: nio.MatrixRoom,
    event: nio.Event,
    kind: EventKind,
    event_class: EventClass,
) -> None:
    """Persist one fixture through the journal and wake its semantic dispatcher."""
    previous_room_for_id = dispatcher.room_for_id
    dispatcher.room_for_id = lambda room_id: room if room_id == room.room_id else previous_room_for_id(room_id)
    store = cast("PrincipalStore", dispatcher.store)
    await store.admit(
        _inbound_event(room.room_id, event, kind, event_class),
        _projected_event(room.room_id, event, kind, self_sender=room.own_user_id),
    )
    dispatcher.wake()


async def admit_room_event(store: PrincipalStore, room_id: str, event_id: str) -> None:
    """Record that sync delivered one event in a room, as it does before any redaction of it arrives."""
    await store.admit(
        InboundEvent(
            event_id=event_id,
            room_id=room_id,
            thread_id=None,
            kind=EventKind.MESSAGE,
            event_class=EventClass.CONTEXT_ONLY,
            sender="@user:example.org",
            origin_server_ts=0,
            source={},
        ),
    )


async def answer_journal_source(
    principal: PrincipalStore,
    *,
    entity_name: str = "general",
    prompt: EligiblePrompt,
    room_id: str,
    thread_id: str,
    generation: str = "answer-generation",
    acknowledge: bool = True,
    initial_event_id: str | None = None,
) -> ReplyRowRequest:
    """Exercise the real span and FINAL enqueue with evidence supplied by its caller."""
    event_id = prompt.logical_event_id
    await principal.replies.write_generation(generation)
    sources = (event_id,)
    discovery = (prompt.authored_event_id,) if prompt.authored_event_id != event_id else ()
    claim = rl.ClaimRequest(
        span_id=f"span:{event_id}",
        delivery_id=event_id,
        sources=ResponseSources(sources, sources, discovery),
        bot_generation=generation,
        now_ns=10,
        membership_epoch=await principal.membership_epoch(room_id),
        new_reply_id=f"reply:{event_id}",
        entity_name=entity_name,
        room_id=room_id,
        thread_id=thread_id,
        empty_presentation="{}",
    )
    assert (await principal.replies.claim(claim)).transition.claimed is not None
    if initial_event_id is not None:
        initial = await principal.enqueue_reply_row(
            ReplyRowRequest(
                reply_id=claim.new_reply_id,
                span_id=claim.span_id,
                stage=rl.WriteStage.INITIAL,
                placeholder_only=True,
                decide=lambda reply, span: rl.enqueue_initial(
                    reply,
                    span,
                    shown="Thinking",
                    placeholder_only=True,
                    prepared_revision=reply.revision,
                    now_ns=15,
                ),
            ),
            PreparedReplyRow(payload={"msgtype": "m.text", "body": "Thinking"}),
        )
        assert initial is not None
        assert initial.applied.transition.applied
        assert await principal.claim_matrix_delivery(delivery_id=event_id, stage=rl.WriteStage.INITIAL)
        await principal.acknowledge_matrix_delivery(
            delivery_id=event_id,
            stage=rl.WriteStage.INITIAL,
            event_id=initial_event_id,
            delivered_projections=(),
        )
    request = ReplyRowRequest(
        reply_id=claim.new_reply_id,
        span_id=claim.span_id,
        stage=rl.WriteStage.FINAL,
        eligible_prompts=(prompt,),
        decide=lambda reply, span: rl.finish(
            reply,
            span,
            rl.TerminalWrite(shown="answer", prepared_revision=reply.revision, state=rl.ReplyState.COMPLETED),
            now_ns=20,
        ),
    )
    final = await principal.enqueue_reply_row(
        request,
        PreparedReplyRow(payload={"msgtype": "m.text", "body": "answer"}, result={RUN_SUCCEEDED_RESULT_KEY: True}),
    )
    assert final is not None
    assert final.applied.transition.applied
    if acknowledge:
        await acknowledge_journal_answer(principal, event_id)
    return request


async def acknowledge_journal_answer(principal: PrincipalStore, event_id: str) -> None:
    """Acknowledge a queued FINAL with a deterministic Matrix event ID."""
    assert await principal.claim_matrix_delivery(delivery_id=event_id, stage=rl.WriteStage.FINAL)
    await principal.acknowledge_matrix_delivery(
        delivery_id=event_id,
        stage=rl.WriteStage.FINAL,
        event_id=f"$answer-{event_id[1:]}",
        delivered_projections=(),
    )


async def record_room_history_recovery(store: PrincipalStore, room_id: str) -> RoomHistoryRecovery | None:
    """Record that a room's history could not be proven continuous, serialized with membership fencing as admission is."""
    return await store._write(journal._record_room_history_recovery, room_id)


def _membership_position(transaction: Transaction, principal_id: str, room_id: str) -> RoomMembershipPosition:
    row = transaction.fetchone(
        "SELECT membership_epoch, departure_fenced FROM room_membership WHERE principal_id = ? AND room_id = ?",
        (principal_id, room_id),
    )
    if row is None:
        return RoomMembershipPosition("leave", 0)
    return RoomMembershipPosition("leave" if row["departure_fenced"] else "join", row["membership_epoch"])


async def membership_position(store: PrincipalStore, room_id: str) -> RoomMembershipPosition:
    """Return the journal tenure that owns this room's events and deliveries, as the membership row records it."""
    return await store._read(_membership_position, room_id)


class PlanRecorder:
    """Transaction stub recording SQLite EXPLAIN QUERY PLAN output for each query executed against it."""

    def __init__(
        self,
        database: sqlite3.Connection,
        *,
        fetchone_result: Mapping[str, object] | None = None,
    ) -> None:
        self._database = database
        self._fetchone_result = fetchone_result
        self.plans: list[str] = []

    def fetchall(self, sql: str, params: Sequence[object] = ()) -> tuple[Mapping[str, object], ...]:
        """Record the query plan for *sql* and return an empty result set."""
        rows = self._database.execute("EXPLAIN QUERY PLAN " + render(sql, SQLITE_DIALECT), tuple(params))
        self.plans.append(" | ".join(row[-1] for row in rows))
        return ()

    def fetchone(self, sql: str, params: Sequence[object] = ()) -> Mapping[str, object] | None:
        """Record the query plan for *sql* and return *fetchone_result*."""
        self.fetchall(sql, params)
        return self._fetchone_result

    def record(self, fn: Callable[[Transaction], object]) -> list[str]:
        """Run *fn* against this recorder and return only the plans it recorded."""
        start = len(self.plans)
        fn(cast("Transaction", self))
        return self.plans[start:]


@contextmanager
def sqlite_plan_database(path: Path) -> Iterator[sqlite3.Connection]:
    """Open and close an empty un-ANALYZEd SQLite journal schema for query-plan inspection."""
    with closing(sqlite3.connect(path)) as database:
        for statement in schema_statements(SQLITE_DIALECT):
            database.execute(statement)
        database.commit()
        yield database
