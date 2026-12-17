"""The principal-bound store view runtime code is given.

One database may hold many bots. A bot's operational methods take no
``principal_id`` at all, so reading or settling another bot's rows is not
something it can express. Cross-principal reads belong to the shared store.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING
from uuid import UUID

from . import (
    approval_continuations,
    approval_signals,
    interactive_questions,
    journal,
    reads,
    replies,
    room_claims,
    tool_jobs,
    turn_rows,
)
from .approval_signals import ApprovalSignals
from .goals import GoalStore
from .history_recovery import HistoryRecoveryState
from .identity import agent_of_principal
from .models import (
    IngestionConsumer,
    IngestionConsumerBindingError,
)
from .tool_jobs import SavedToolJob  # noqa: TC001 - part of this module's runtime return types
from .views import (
    ApprovalDeliveryView,
    DispatchView,
    ExportProjectionView,
    IngestionBatchAdmissionView,
    PendingTurnView,
    RelationView,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Sequence
    from datetime import datetime
    from pathlib import Path

    from mindroom.interactive_models import InteractivePrompt, InteractiveSelection
    from mindroom.turn_record import TurnRecord
    from mindroom.turn_restrictions import TurnRestrictions

    from .approval_continuations import ApprovalContinuation
    from .backend import Backend, Transaction, TransactionBackend
    from .history_recovery import RoomHistoryRecovery
    from .models import (
        AdmissionResult,
        InboundEvent,
        ResponseRecoveryState,
        RoomMembershipPosition,
    )
    from .projection import ProjectedEvent
    from .tool_jobs import ToolJobSnapshotUpdate

__all__ = ["EventJournalStore", "PrincipalStore", "ToolJobStore"]

_DEFAULT_APPROVAL_CONTINUATION_OWNER_LIMIT = 100


def _consumer(transaction: Transaction, principal_id: str, generation: UUID, stream_id: UUID | None) -> IngestionConsumer:  # fmt: skip
    if stream_id is None:
        transaction.execute("INSERT INTO matrix_sync_consumers (principal_id, consumer_generation, stream_id) VALUES (?, ?, NULL) ON CONFLICT (principal_id) DO NOTHING", (principal_id, str(generation)))  # fmt: skip
    else:
        transaction.execute("UPDATE matrix_sync_consumers SET stream_id = ? WHERE principal_id = ? AND consumer_generation = ? AND (stream_id IS NULL OR stream_id = ?) AND NOT EXISTS (SELECT 1 FROM matrix_sync_consumers WHERE stream_id = ?)", (str(stream_id), principal_id, str(generation), str(stream_id), str(stream_id)))  # fmt: skip
    row = transaction.fetchone("SELECT * FROM matrix_sync_consumers WHERE principal_id = ?", (principal_id,))
    if row is None:
        raise IngestionConsumerBindingError
    try:
        consumer = IngestionConsumer(UUID(str(row["consumer_generation"])), None if row["stream_id"] is None else UUID(str(row["stream_id"])))  # fmt: skip
    except (KeyError, TypeError, ValueError) as error:
        raise IngestionConsumerBindingError from error
    if stream_id is not None and consumer != IngestionConsumer(generation, stream_id):
        raise IngestionConsumerBindingError
    return consumer


def _deleted_events(
    transaction: Transaction,
    principal_id: str,
    room_id: str,
    event_ids: tuple[str, ...],
) -> frozenset[str]:
    # Deletions are kept per agent, which a principal's id names.
    return turn_rows.deleted_events(transaction, agent_of_principal(principal_id), room_id, event_ids)


@dataclass(frozen=True, slots=True)
class PrincipalStore(
    DispatchView,
    PendingTurnView,
    RelationView,
    ExportProjectionView,
    ApprovalDeliveryView,
    IngestionBatchAdmissionView,
):
    """Everything one bot may durably do, scoped to that bot.

    Each view it inherits is one collaborator's slice; the operations declared
    here are the ones no collaborator's view names.
    """

    _approval_signals: ApprovalSignals

    @property
    def goals(self) -> GoalStore:
        """The conversation slot is shared across all responders."""
        return GoalStore(self._backend)

    async def load_or_create_ingestion_consumer(self, *, new_generation: UUID) -> IngestionConsumer:  # noqa: D102
        return await self._write(_consumer, new_generation, None)

    async def bind_ingestion_stream(self, *, generation: UUID, stream_id: UUID) -> IngestionConsumer:  # noqa: D102
        try:
            return await self._write(_consumer, generation, stream_id)
        except Exception as error:
            if getattr(error, "sqlite_errorname", None) != "SQLITE_CONSTRAINT_UNIQUE" and getattr(error, "sqlstate", None) != "23505":  # fmt: skip
                raise
            owner = await self._backend.read(lambda tx: tx.fetchone("SELECT principal_id FROM matrix_sync_consumers WHERE stream_id = ?", (str(stream_id),)))  # fmt: skip
            if owner is not None and owner["principal_id"] != self._principal_id:
                raise IngestionConsumerBindingError from error
            raise

    async def admit(
        self,
        event: InboundEvent,
        projected: ProjectedEvent | None = None,
    ) -> AdmissionResult:
        """Admit one event and update the projection in a single transaction."""
        return await self._write(journal.admit_snapshotting_source, event, projected)

    async def record_follow_up_turn_restrictions(
        self,
        event_id: str,
        restrictions: TurnRestrictions,
    ) -> TurnRestrictions:
        """Persist and return the combined restrictions for a pending job follow-up."""
        return await self._write(journal.record_follow_up_turn_restrictions, event_id, restrictions)

    async def response_recovery_state(self, turn_record: TurnRecord) -> ResponseRecoveryState:
        """Read one response's durable handoff through the reserved recovery lane."""
        return await self._recovery_read(journal.response_recovery_state, turn_record)

    async def ingestion_membership_position(self, room_id: str) -> RoomMembershipPosition | None:
        """Return the producer position, or None until its first membership admission."""
        return await self._read(journal.ingestion_membership_position, room_id)

    async def interactive_prompt_is_current(
        self,
        *,
        room_id: str,
        question_event_id: str,
        expected: InteractivePrompt,
    ) -> bool:
        """Return whether projection still exposes one prompt in its active membership."""
        return await self._write(
            interactive_questions.prompt_is_current,
            room_id=room_id,
            question_event_id=question_event_id,
            expected=expected,
        )

    async def claim_interactive_text(
        self,
        *,
        source_event_id: str,
    ) -> interactive_questions.TextAnswerClaimResult:
        """Claim the frozen selection, distinguish an exact loss, or leave an unbound digit alone."""
        return await self._write(interactive_questions.claim_text, source_event_id=source_event_id)

    async def stored_selection(self, source_event_id: str) -> InteractiveSelection | None:
        """Read a selection that still has a projected revision to replay."""
        return await self._read(interactive_questions.stored_selection, source_event_id)

    async def stored_selection_revision(self, source_event_id: str) -> str | None:
        """Read the exact Matrix revision a source selected."""
        return await self._read(interactive_questions.stored_selection_revision, source_event_id)

    async def claim_plugin_answer(
        self,
        *,
        room_id: str,
        question_event_id: str,
        revision_event_id: str,
        option: int,
        receipt_encryption: bool | None,
        physical_sender: str,
        run_requester_id: str,
        contact_owner_id: str | None,
        allows_timestamp: Callable[[int], bool] | None = None,
        proven_recovery: RoomHistoryRecovery | None = None,
    ) -> interactive_questions.PluginAnswerClaimResult:
        """Atomically admit the plugin answer if the current revision is still available."""
        try:
            return await self._write(
                interactive_questions.claim_plugin_answer,
                room_id=room_id,
                question_event_id=question_event_id,
                revision_event_id=revision_event_id,
                option=option,
                receipt_encryption=receipt_encryption,
                physical_sender=physical_sender,
                run_requester_id=run_requester_id,
                contact_owner_id=contact_owner_id,
                allows_timestamp=allows_timestamp,
                proven_recovery=proven_recovery,
            )
        except interactive_questions.PluginAnswerLostError:
            return "already_answered"

    async def deleted_event_ids(self, room_id: str, event_ids: tuple[str, ...]) -> frozenset[str]:
        """Return which of these events are deleted: redacted, or answering for a relayed message that was."""
        return await self._read(_deleted_events, room_id, event_ids)

    async def later_message_exists(
        self,
        *,
        room_id: str,
        thread_id: str | None,
        source_event_ids: tuple[str, ...],
        excluded_senders: frozenset[str],
        whole_room: bool = False,
    ) -> bool:
        """Return whether someone outside ``excluded_senders`` posted a non-poll message after these sources."""
        return await self._read(
            reads.later_message_exists,
            room_id=room_id,
            thread_id=thread_id,
            source_event_ids=source_event_ids,
            excluded_senders=excluded_senders,
            whole_room=whole_room,
        )


@dataclass(frozen=True, slots=True)
class EventJournalStore:
    """The shared backend, which hands out per-principal views."""

    backend: Backend
    # What this store's committed approval writes tell the process; its backend publishes them here.
    approval_signals: ApprovalSignals

    @classmethod
    def open_sqlite(cls, database_path: Path) -> EventJournalStore:
        """Open a single-writer SQLite store."""
        from .sqlite_backend import SqliteBackend  # noqa: PLC0415 - backend chosen at runtime

        signals = ApprovalSignals()
        return cls(backend=SqliteBackend.open(database_path, publish=signals.publish), approval_signals=signals)

    @classmethod
    def open_postgres(cls, database_url: str) -> EventJournalStore:
        """Open a PostgreSQL store."""
        from .postgres_backend import PostgresBackend  # noqa: PLC0415 - keeps psycopg optional

        signals = ApprovalSignals()
        return cls(backend=PostgresBackend.open(database_url, publish=signals.publish), approval_signals=signals)

    @property
    def goals(self) -> GoalStore:
        """The conversation slot is shared across all responders."""
        return GoalStore(self.backend)

    def principal(self, principal_id: str) -> PrincipalStore:
        """Return the bound view for one bot."""
        if not principal_id:
            msg = "An event-journal principal requires an identity"
            raise ValueError(msg)
        return PrincipalStore(
            _backend=self.backend,
            _principal_id=principal_id,
            _approval_signals=self.approval_signals,
        )

    async def interactive_question_owner(self, question_event_id: str) -> interactive_questions.QuestionOwner | None:
        """Find the candidate principal and room without deciding whether the prompt is answerable."""
        return await self.backend.read(
            partial(interactive_questions.question_owner, question_event_id=question_event_id),
        )

    async def has_open_interactive_text_prompt(
        self,
        *,
        room_id: str,
        thread_id: str | None,
        selection_key: str,
        source_event_id: str,
        eligible_principal_ids: tuple[str, ...],
    ) -> bool:
        """Return whether an eligible owner expects this answer or any owner already classified it."""
        return await self.backend.read(
            partial(
                interactive_questions.has_open_text_prompt,
                room_id=room_id,
                thread_id=thread_id,
                selection_key=selection_key,
                source_event_id=source_event_id,
                eligible_principal_ids=eligible_principal_ids,
            ),
        )

    async def redacted_event_ids(self, refs: Sequence[tuple[str, str]]) -> set[tuple[str, str]]:
        """Look up a page's Matrix event references across journal principals in one short read."""
        _, _, redacted = await self.audit_redactions_snapshot((), refs)
        return redacted

    async def audit_redactions_snapshot(
        self,
        room_ids: Sequence[str],
        refs: Sequence[tuple[str, str]],
    ) -> tuple[set[str], set[str], set[tuple[str, str]]]:
        """Read rooms with unfinished recovery, rooms still repairable, and known redactions together."""
        if not room_ids and not refs:
            return set(), set(), set()
        room_placeholders = ", ".join("?" for _ in room_ids)
        pairs = ", ".join("(?, ?)" for _ in refs)
        params = tuple(part for ref in refs for part in ref)

        def read(transaction: Transaction) -> tuple[set[str], set[str], set[tuple[str, str]]]:
            recovery = (
                transaction.fetchall(
                    f"""SELECT DISTINCT room_id, state FROM room_history_recovery
                WHERE room_id IN ({room_placeholders}) AND state IN (?, ?)""",  # noqa: S608 - only placeholders vary
                    (*room_ids, HistoryRecoveryState.REPAIRABLE.value, HistoryRecoveryState.TRUNCATED.value),
                )
                if room_ids
                else ()
            )
            unfinished = {str(row["room_id"]) for row in recovery}
            repairable = {str(row["room_id"]) for row in recovery if row["state"] == HistoryRecoveryState.REPAIRABLE}
            if not pairs:
                return unfinished, repairable, set()
            redacted = {
                (str(row["room_id"]), str(row["event_id"]))
                for row in transaction.fetchall(
                    f"""WITH refs(room_id, event_id) AS (VALUES {pairs})
                    SELECT refs.room_id, refs.event_id FROM refs
                    WHERE EXISTS (
                        SELECT 1 FROM event_redactions AS redaction
                        WHERE redaction.room_id = refs.room_id AND redaction.event_id = refs.event_id
                    )""",  # noqa: S608 - only placeholder tuples are interpolated
                    params,
                )
            }
            return unfinished, repairable, redacted

        return await self.backend.read(read)

    async def unfinished_room_history_recovery_principals(self, room_ids: Sequence[str]) -> dict[str, set[str]]:
        """List the principals that still owe history recovery in each room, including offline ones."""
        if not room_ids:
            return {}
        return await self.backend.read(
            partial(journal.unfinished_room_history_recovery_principals, room_ids=tuple(room_ids)),
        )

    async def load_approval_signals(self) -> None:
        """Load every principal's paused replies into the approval signals, before any bot follows them."""
        await self.backend.write(approval_signals.load)

    async def approval_continuations(
        self,
        *,
        limit: int = _DEFAULT_APPROVAL_CONTINUATION_OWNER_LIMIT,
        after: str | None = None,
    ) -> tuple[tuple[str, ApprovalContinuation], ...]:
        """Return one bounded page of continuations after the approval id ``after``, with their journal principals."""
        return await self.backend.read(
            lambda transaction: approval_continuations.all_owners(
                transaction,
                limit=limit,
                after=after,
            ),
        )

    async def hold_exclusively(self, identity: str) -> bool:
        """Claim this journal for one runtime until it closes; ``False`` when another runtime holds it."""
        return await self.backend.hold_exclusively(identity)

    async def still_usable(self) -> bool:
        """Return whether this runtime's claim on the journal still holds and the journal can still be used."""
        return await self.backend.still_usable()

    async def reply_delivery_open(self, entity_name: str, reply_id: str, delivery_id: str) -> bool:
        """Check whether this reply can still reclaim the named delivery."""
        return await self.backend.read(lambda t: replies.has_open_delivery(t, entity_name, reply_id, delivery_id))

    async def end_entity_replies(self, ends: Callable[[str], bool], *, now_ns: int) -> int:
        """End the open replies of the entities ``ends`` names, settling their runtime sources; return how many ended."""
        return await self.backend.write(
            lambda transaction: replies.end_entity_replies(transaction, ends, now_ns=now_ns),
        )

    async def claim_room_event(self, room_id: str, event_id: str, purpose: str, owner: str) -> str:
        """Save ``owner`` for one room event's purpose unless one is saved; return the saved owner (first writer wins).

        Shared across principals: the claim says which bot does a once-per-event job, so every bot must read one row.
        """
        now_ns = time.time_ns()
        return await self.backend.write(
            lambda transaction: room_claims.claim(transaction, room_id, event_id, purpose, owner, now_ns=now_ns),
        )

    async def room_event_owner(self, room_id: str, event_id: str, purpose: str) -> str | None:
        """Return the owner saved for one room event's purpose, saving none."""
        return await self.backend.read(lambda t: room_claims.saved_owner(t, room_id, event_id, purpose))

    async def command_events_among(self, room_id: str, event_ids: tuple[str, ...]) -> frozenset[str]:
        """Return claimed command events in this history, regardless of which bot owned them."""
        if not event_ids:
            return frozenset()
        return await self.backend.read(lambda t: room_claims.command_events_among(t, room_id, event_ids))

    async def generation(self, *, new_generation: str) -> str:
        """Return this database's identity, minting it the first time it is opened.

        Shared across principals rather than per-principal: the thing being
        identified is the database, and every principal in it lost the same
        history if it were replaced.
        """
        return await self.backend.write(
            lambda transaction: journal.store_generation(transaction, new_generation=new_generation),
        )

    async def existing_generation(self) -> str | None:
        """Return this database's identity without minting one, or ``None`` if unused.

        The distinction matters to the caller that decides whether this install
        may use the database at all: a database with no generation has never
        been opened by anything, which is a different operator problem from one
        carrying another install's generation. Minting on the way past would
        erase that difference.
        """
        return await self.backend.read(journal.read_generation)

    def turn_records(self, agent_name: str) -> turn_rows.TurnRecordStore:
        """Return the agent-scoped turn-row view.

        Not a ``PrincipalStore`` method, because turn records are not scoped to
        a Matrix identity. They record that a message was answered, which stays
        true across a re-login; scoping them per principal would make a bot
        that logs in as a new device answer everything a second time.
        """
        if not agent_name:
            msg = "Turn records require an agent name"
            raise ValueError(msg)
        return turn_rows.TurnRecordStore(backend=self.backend, agent_name=agent_name)

    def tool_jobs(self, runtime_generation: str) -> ToolJobStore:
        """Return the background tool jobs as one runtime generation saves them.

        Jobs belong to the install, not to a bot, so this is not a principal view
        either. The generation fences writes: whichever runtime last took
        ownership is the only one whose saves land.
        """
        return ToolJobStore(_backend=self.backend, _runtime_generation=runtime_generation)

    async def close(self) -> None:
        """Release every connection the backend owns."""
        await self.backend.close()


@dataclass(frozen=True, slots=True)
class ToolJobStore:
    """Background tool jobs, written only by the runtime generation that last took ownership.

    A snapshot and its outcome payload commit together, so a reader never sees
    one without the other, and a crash leaves no payload that nothing references.
    """

    _backend: TransactionBackend
    _runtime_generation: str

    @classmethod
    @asynccontextmanager
    async def private_memory(cls, runtime_generation: str) -> AsyncIterator[ToolJobStore]:
        """Open a private job store that discards its journal on exit."""
        from .sqlite_backend import MemorySqliteBackend  # noqa: PLC0415 - backend chosen at runtime

        backend = MemorySqliteBackend.open()
        try:
            yield cls(_backend=backend, _runtime_generation=runtime_generation)
        finally:
            await backend.close()

    async def take_ownership(self) -> None:
        """Become the only writer of every job; an older runtime's later saves are refused."""
        await self._backend.write(
            lambda transaction: tool_jobs.take_ownership(transaction, self._runtime_generation),
        )

    async def require_ownership(self) -> None:
        """Raise ``_ToolJobOwnershipLostError`` unless this generation still owns every job."""
        await self._backend.write(
            lambda transaction: tool_jobs.require_ownership(transaction, self._runtime_generation),
        )

    async def load_all(self) -> tuple[SavedToolJob, ...]:
        """Return every saved job."""
        return await self._backend.read(tool_jobs.load_all)

    async def load_startup(self) -> tuple[SavedToolJob, ...]:
        """Return only active, unconsumed, workflow, or workflow-node jobs."""
        return await self._backend.read(tool_jobs.load_startup)

    async def load_cold_ids(self, *, length: int) -> set[str]:
        """Return cold job IDs of the requested length without their snapshots."""
        return await self._backend.read(partial(tool_jobs.load_cold_ids, length=length))

    async def load_ended_rooms(self) -> frozenset[tuple[str, str]]:
        """Return distinct ``(recipient, room_id)`` pairs retaining cold terminal jobs."""
        return await self._backend.read(tool_jobs.load_ended_rooms)

    async def load_by_id(self, job_id: str, *, cold_only: bool = False) -> SavedToolJob | None:
        """Return one saved job by its exact ID, or None."""
        return await self._backend.read(partial(tool_jobs.load_by_id, job_id=job_id, cold_only=cold_only))

    async def load_by_prefix(self, prefix: str) -> tuple[SavedToolJob, ...]:
        """Return non-inline saved jobs whose ID starts with *prefix*."""
        return await self._backend.read(partial(tool_jobs.load_by_prefix, prefix=prefix))

    async def load_listable(
        self,
        *,
        recipient: str,
        room_id: str | None,
        session_id: str,
        limit: int | None = None,
        after_updated_at_us: int | None = None,
        after_job_id: str | None = None,
    ) -> tuple[tool_jobs.ListableToolJob, ...]:
        """Return cold non-inline jobs for one session in list order, optionally after a page cursor."""
        return await self._backend.read(
            partial(
                tool_jobs.load_listable,
                recipient=recipient,
                room_id=room_id,
                session_id=session_id,
                limit=limit,
                after_updated_at_us=after_updated_at_us,
                after_job_id=after_job_id,
            ),
        )

    async def load_expirable(self, *, inline_before: datetime, ended_before: datetime) -> tuple[SavedToolJob, ...]:
        """Return terminal saved jobs older than the inline or non-inline retention cutoff."""
        return await self._backend.read(
            partial(tool_jobs.load_expirable, inline_before=inline_before, ended_before=ended_before),
        )

    async def load_by_delegation_ids(self, delegation_ids: Sequence[str]) -> tuple[SavedToolJob, ...]:
        """Return saved delegation jobs matching any ID in *delegation_ids*."""
        if not delegation_ids:
            return ()
        return await self._backend.read(partial(tool_jobs.load_by_delegation_ids, delegation_ids=delegation_ids))

    async def accept(self, job_id: str, job_json: str) -> None:
        """Save a newly accepted job, refusing an ID that is still saved."""
        await self._backend.write(
            lambda transaction: tool_jobs.accept(transaction, self._runtime_generation, job_id, job_json),
        )

    async def save(
        self,
        job_id: str,
        job_json: str,
        result_payload_json: str | None = None,
        *,
        approval_end_reason: str | None,
    ) -> None:
        """Replace a job's snapshot, with its outcome payload when one is given; a save that ends the job's approvals denies its cards with ``approval_end_reason``."""
        update = tool_jobs.ToolJobSnapshotUpdate(job_id, job_json, result_payload_json, approval_end_reason)
        await self._backend.write(
            lambda transaction: tool_jobs.save_many(transaction, self._runtime_generation, (update,)),
        )

    async def save_many(self, updates: Sequence[ToolJobSnapshotUpdate]) -> None:
        """Replace multiple jobs' snapshots in one owned transaction."""
        if not updates:
            return
        await self._backend.write(
            lambda transaction: tool_jobs.save_many(transaction, self._runtime_generation, updates),
        )

    async def load_payload(self, job_id: str) -> str | None:
        """Return a job's outcome payload, or ``None`` when it has none or no longer exists."""
        return await self._backend.read(lambda transaction: tool_jobs.load_payload(transaction, job_id))

    async def delete(self, job_id: str) -> None:
        """Forget a job together with its payload."""
        await self._backend.write(
            lambda transaction: tool_jobs.delete(transaction, self._runtime_generation, job_id),
        )
