"""Typed values crossing the event-journal boundary."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, StrEnum
from typing import TYPE_CHECKING

from mindroom.interactive_models import INTERACTIVE_PROMPT_KEY

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any
    from uuid import UUID

    from mindroom.reply_lifecycle import Reply, WriteStage
    from mindroom.turn_record import TurnRecord

    from .projection import ProjectedEvent
    from .replies import PostCommitEffect

__all__ = [
    "FOLLOW_UP_ID_PREFIX",
    "LIVE_TURN_KINDS",
    "MATRIX_SEGMENT_PAYLOADS_RESULT_KEY",
    "RUNTIME_SOURCE_KINDS",
    "TURN_BACKED_KINDS",
    "WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX",
    "AdmissionFacts",
    "AdmissionResult",
    "ConversationCursor",
    "ConversationPage",
    "DeliveryAcknowledgement",
    "DeliveryProjectionPendingError",
    "DepartureSource",
    "EventClass",
    "EventKind",
    "FinalAnswerEnqueue",
    "HydrationCoverage",
    "HydrationPolicy",
    "InboundEvent",
    "IngestionBatchAdmission",
    "IngestionBatchIntegrityError",
    "IngestionBatchSequenceError",
    "IngestionBatchValidationError",
    "IngestionConsumer",
    "IngestionConsumerBindingError",
    "IngestionRecordAdmission",
    "IngestionRecordDisposition",
    "JournalEvent",
    "MatrixDelivery",
    "PendingPage",
    "PermanentDeliveryFailure",
    "RefreshRequest",
    "ReplyRowFacts",
    "ResponseRecoveryState",
    "RoomMembershipPosition",
    "RoomPage",
    "SemanticConsumer",
    "UnreadableMatrixDelivery",
    "VisibleMessage",
]

MATRIX_SEGMENT_PAYLOADS_RESULT_KEY = "io.mindroom.matrix_segment_payloads"


class IngestionConsumerBindingError(RuntimeError):
    """The durable consumer identity disagrees with a requested binding."""


class IngestionBatchValidationError(RuntimeError): ...  # noqa: D101


class IngestionBatchIntegrityError(RuntimeError): ...  # noqa: D101


class IngestionBatchSequenceError(RuntimeError): ...  # noqa: D101


@dataclass(frozen=True, slots=True)
class IngestionConsumer:  # noqa: D101
    generation: UUID
    stream_id: UUID | None


class EventClass(StrEnum):
    """Whether an admitted event may start semantic work.

    Timeline classes come from nio's per-event provenance at admission;
    membership state snapshots are always context-only. MindRoom never
    recomputes actionability from cursors, timestamps, or pagination shapes.
    """

    ACTIONABLE = "actionable"
    CONTEXT_ONLY = "context_only"


class EventKind(StrEnum):
    """The one semantic purpose an admitted event carries."""

    MESSAGE = "message"
    MEDIA = "media"
    SCHEDULE_TRIGGER = "schedule_trigger"
    # A room's steward tells the responder it selected to answer a person's message.
    ROUTE = "route"
    REACTION = "reaction"
    APPROVAL = "approval"
    ROOM_LIFECYCLE = "room_lifecycle"
    RTC = "rtc"
    REDACTION = "redaction"
    OPAQUE_HISTORY = "opaque_history"
    # A runtime source, not a Matrix event: background jobs ended that no reply collected.
    JOB_FOLLOW_UP = "job_follow_up"
    TURN_RERUN = "turn_rerun"
    # A target owes a manual history fold, not a reply.
    COMPACTION = "compaction"
    # A person asks from their client to cancel background jobs.
    JOB_CANCEL = "job_cancel"
    # A person acts on a workflow run from their client: resumes it, or answers its question.
    WORKFLOW_CONTROL = "workflow_control"
    WORKFLOW_ANSWER = "workflow_answer"


# Kinds whose work outlives its callback, because the callback only starts a
# turn. Their events stay pending until that turn's answer is durably owed.
#
# This lives beside the kinds rather than with the dispatcher that acts on
# them, because the journal's own reads need it too: a replay guard asking
# "is there newer unfinished work here" means work that can still answer, and
# pending alone does not mean that. Thread membership is derived from content
# for every readable kind alike, so a pending reaction or approval can sit
# in a thread and be mistaken for an unanswered turn.
TURN_BACKED_KINDS = frozenset({EventKind.MESSAGE, EventKind.MEDIA, EventKind.SCHEDULE_TRIGGER, EventKind.ROUTE})
LIVE_TURN_KINDS = frozenset({EventKind.MESSAGE, EventKind.ROUTE})
# Runtime sources admitted by MindRoom itself rather than Matrix sync; nothing for Matrix ingress to parse.
RUNTIME_SOURCE_KINDS = frozenset({EventKind.JOB_FOLLOW_UP, EventKind.COMPACTION, EventKind.TURN_RERUN})

FOLLOW_UP_ID_PREFIX = "job-follow-up:"
# Unlike an ordinary job wake, this source belongs to the exact membership that admitted the decision.
WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX = f"{FOLLOW_UP_ID_PREFIX}workflow-control:"


class SemanticConsumer(StrEnum):
    """The one application consumer that claimed a multi-purpose event.

    A reaction can mean several unrelated things — a stop request, a tool
    approval, an answer to an interactive question — and only one of them may
    act on it. The claim is durable so that a replay after a crash cannot let a
    second consumer also act.
    """

    APPROVAL_REPLY = "approval_reply"
    CONFIG_CONFIRMATION = "config_confirmation"
    TOOL_APPROVAL_REACTION = "tool_approval_reaction"
    STOP_REACTION = "stop_reaction"
    INTERACTIVE_REACTION = "interactive_reaction"
    REACTION_HOOKS = "reaction_hooks"


class AdmissionResult(StrEnum):
    """What durable admission did with one event."""

    ADMITTED = "admitted"
    DUPLICATE = "duplicate"
    MEMBERSHIP_FENCED = "membership_fenced"


class IngestionRecordDisposition(StrEnum):
    """The one durable application owned by an ingestion record."""

    SEMANTIC_EVENT = "semantic_event"
    ROOM_LIFECYCLE = "room_lifecycle"
    HISTORY_LOSS = "history_loss"
    COMPATIBILITY_ONLY = "compatibility_only"


@dataclass(frozen=True, slots=True)
class AdmissionFacts:
    """Receipt novelty and fresh semantic-dispatch eligibility."""

    receipt_new: bool
    semantic_event_new: bool
    record_facts: tuple[AdmissionFacts, ...] = ()

    def __post_init__(self) -> None:
        """Reject malformed or impossible protocol facts."""
        if type(self.receipt_new) is not bool or type(self.semantic_event_new) is not bool:
            msg = "Admission facts must be exact booleans"
            raise TypeError(msg)
        if self.semantic_event_new and not self.receipt_new:
            msg = "A new semantic effect requires a new receipt"
            raise ValueError(msg)


class DeliveryProjectionPendingError(RuntimeError):
    """An interactive source arrived before a visible delivery was projected."""

    def __init__(self, message: str, *, room_id: str | None = None) -> None:
        """Record which room is blocked, when known."""
        super().__init__(message)
        self.room_id = room_id


class DepartureSource(StrEnum):
    """The producer source of one admitted membership transition."""

    LOCAL = "local"
    REPORTED = "reported"


@dataclass(frozen=True, slots=True)
class RoomMembershipPosition:
    """A canonical membership and epoch within its journal or producer domain."""

    membership: str
    membership_epoch: int

    def __post_init__(self) -> None:
        """Reject noncanonical membership positions at the typed boundary."""
        if type(self.membership) is not str or self.membership not in {"join", "leave"}:
            msg = "membership must be exactly 'join' or 'leave'"
            raise ValueError(msg)
        if type(self.membership_epoch) is not int or self.membership_epoch < 0:
            msg = "membership_epoch must be a nonnegative int"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class InboundEvent:
    """One Matrix event offered to durable admission.

    Carries no ``principal_id``: the bound store supplies it, so a caller
    cannot admit into another bot's journal.
    """

    event_id: str
    room_id: str
    thread_id: str | None
    kind: EventKind
    event_class: EventClass
    sender: str
    origin_server_ts: int
    source: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class IngestionRecordAdmission:  # noqa: D101
    disposition: IngestionRecordDisposition
    source: DepartureSource | None = None
    room_id: str | None = None
    previous_membership: str | None = None
    membership: str | None = None
    previous_membership_epoch: int | None = None
    membership_epoch: int | None = None
    event: InboundEvent | None = None
    projected: ProjectedEvent | None = None
    live_turn_generation: str | None = None


@dataclass(frozen=True, slots=True)
class IngestionBatchAdmission:
    """Ordered effects from one batch on the principal-bound stream."""

    stream_id: UUID
    sequence: int
    records: tuple[IngestionRecordAdmission, ...]


@dataclass(frozen=True, slots=True)
class JournalEvent:
    """One admitted event replayed from the journal.

    Carries neither the class that decided whether it was actionable nor the
    membership it was admitted under. Both are settled at admission and read
    from the row by the journal itself -- the class becomes the ``pending``
    state, and delivery ownership is derived from the admitted row when intent
    is recorded. Replaying them beside the event would offer a consumer a
    second, staler way to ask the same questions.
    """

    event_id: str
    room_id: str
    thread_id: str | None
    kind: EventKind
    sender: str
    origin_server_ts: int
    source: Mapping[str, object]
    receipt_order: int
    semantic_consumer: SemanticConsumer | None = None


# A non-empty ``__slots__`` is a TypeError on a subtype of a variable-length
# built-in, so SLOT001 cannot be satisfied by a tuple that carries anything.
class PendingPage(tuple[JournalEvent, ...]):  # noqa: SLOT001
    """One bounded pass over the pending backlog, and where that pass stopped.

    A page *is* the events it found, which is the only thing most callers ever
    wanted, so it is the tuple of them rather than a wrapper around one. What a
    length cannot say is the rest: whether stopping meant the backlog ended or
    the pass ran out of rows it was allowed to look at, and which row the next
    pass should start behind.

    ``resume_after`` is the last raw row examined, not the last event returned.
    A row whose payload cannot be read is dropped from the result but still
    consumed, so a resume point taken from the events would step back onto that
    row on every pass and never get past a stretch of them.
    """

    resume_after: int | None
    reached_end: bool
    unreadable_rows: int

    def __new__(
        cls,
        events: tuple[JournalEvent, ...],
        *,
        resume_after: int | None,
        reached_end: bool,
        unreadable_rows: int,
    ) -> PendingPage:
        """Return one page of pending events alongside how its scan ended."""
        page = super().__new__(cls, events)
        page.resume_after = resume_after
        page.reached_end = reached_end
        page.unreadable_rows = unreadable_rows
        return page


@dataclass(frozen=True, slots=True)
class VisibleMessage:
    """The latest visible revision of one logical conversation message."""

    logical_event_id: str
    room_id: str
    thread_id: str | None
    sender: str
    created_ts: int
    revision_event_id: str
    revision_ts: int
    content: Mapping[str, object]
    event_type: str = "m.room.message"


class HydrationPolicy(IntEnum):
    """A named set of bounds a hydration walk may run under, ordered by cost.

    A walk is limited by three separate ceilings -- logical messages, fetched
    events, and requests -- and a caller is defined by all three of them
    together. Recording only one of the numbers made two policies that differ
    on either of the others indistinguishable, which happens to be harmless
    today because MindRoom's two callers move on every axis at once, and stops
    being harmless the moment a third policy exists or one ceiling is raised
    alone: a walk that stopped under a narrower event budget would look like it
    had already discharged a caller needing a wider one.

    So the durable record names the policy rather than measuring it, and the
    member value is the rank that orders one policy against another. Values are
    spaced so a policy can be added between two existing ones without
    renumbering rows already written under them; zero is reserved for "no walk
    of any policy is on record here".
    """

    PROMPT = 10
    # Rank20 also spent the allowance on unreadable history. A new rank gives
    # those ambiguous incomplete rows one revalidation; complete rows stay warm.
    EXPORT = 30


@dataclass(frozen=True, slots=True)
class HydrationCoverage:
    """What the walks under one membership have proven about one conversation.

    Two facts rather than one, because a single boolean cannot carry both and
    the two defects that follow from dropping either are mirror images. A walk
    that ran out of conversation proved something permanent about the
    conversation; without recording that, a narrower walk finishing later
    un-says it. A walk that ran out of allowance proved something about the
    policy it ran under; without recording *which* policy, a caller cannot tell
    an untried conversation from one where its own bounds have already been
    spent, and pays for the identical walk on every read forever.

    Neither field says anything about history a skipped sync gap lost. That is
    a fact about the room and it is deliberately kept out of here: it is the
    one truncation no walk can repair, so a walk decision that consulted it
    would re-walk that room forever to reach the same answer.
    """

    # Whether some walk reached the start of the conversation. Monotonic within
    # a membership epoch: it is a fact about the conversation, not about the
    # walk that happened to prove it.
    reached_its_end: bool
    # The rank of the widest-ranked `HydrationPolicy` any walk here has run
    # under, or zero if none has. Also monotonic within an epoch, and read as
    # "a walk under a policy at least this wide has already been tried here".
    #
    # A cost decision and not a guarantee. It does not say that no wider walk
    # would get further, which is false: the servers MindRoom runs against
    # collapse superseded `m.replace` events out of pagination, so the same
    # policy can carry a later walk past a ceiling it hit today. It says only
    # that retrying under a policy no wider than this one is not worth paying
    # for. Completeness is `reached_its_end`, and a caller whose correctness is
    # completeness must read that field and never this one.
    attempted_policy_rank: int


@dataclass(frozen=True, slots=True)
class ConversationCursor:
    """A stable position in one conversation's chronological order."""

    created_ts: int
    logical_event_id: str


@dataclass(frozen=True, slots=True)
class RefreshRequest:
    """A logical message whose visible revision must be refetched.

    Produced when the currently visible revision was redacted or withheld as a
    sidecar preview. The revision identity disambiguates projections that do
    not have a journal receipt, while the token identifies the exact debt
    raised for that revision. A refetch installs its result only while both are
    still current.
    """

    room_id: str
    thread_id: str | None
    logical_event_id: str
    revision_event_id: str
    refresh_token: int
    membership_epoch: int
    # The room's projection generation when the debt was read; a departure since then refuses the refetch.
    projection_generation: int = 0


@dataclass(frozen=True, slots=True)
class ConversationPage:
    """One bounded page of a conversation.

    ``messages`` never contains a message whose visible revision was redacted;
    such a message appears in ``refresh_pending`` instead. A caller that must
    not omit content resolves the refresh and reads again, and a caller that
    must not block ignores it. Neither can see the redacted revision.
    """

    messages: tuple[VisibleMessage, ...]
    refresh_pending: tuple[RefreshRequest, ...]
    next_cursor: ConversationCursor | None


@dataclass(frozen=True, slots=True)
class RoomPage:
    """Messages of a whole room after a cursor, oldest first.

    ``last_cursor`` is the position of the last message in ``messages``, which
    a caller passes back as ``after`` to continue. It is ``None`` when nothing
    was returned, which means no progress: keep the cursor you had. The page
    stops before the first message owing a refetch, so the cursor never passes
    one; ``stopped_at`` is that message's position, which a caller that gives
    up on the refetch passes back to skip it. A message owing a refetch is in
    ``refresh_pending`` and not in ``messages``, as in a ``ConversationPage``.
    """

    messages: tuple[VisibleMessage, ...]
    refresh_pending: tuple[RefreshRequest, ...]
    # Whether rows follow the page's, past its limit or its content budgets.
    more: bool
    last_cursor: ConversationCursor | None
    stopped_at: ConversationCursor | None


@dataclass(frozen=True, slots=True)
class ReplyRowFacts:
    """What a reply row's acknowledgement and late edit target need, recorded beside its payload."""

    # Whether the row shows only the reply's placeholder.
    placeholder_only: bool
    # Legacy edits kept this body when their target was bound after preparation.
    new_text: str | None = None


@dataclass(frozen=True, slots=True)
class MatrixDelivery:
    """One claimed, immutable Matrix delivery."""

    delivery_id: str
    stage: WriteStage
    room_id: str
    membership_epoch: int
    thread_id: str | None
    transaction_id: str
    payload: Mapping[str, Any] | None
    edits_event_id: str | None
    acknowledged_event_id: str | None
    # The scan key recovery pages on. Without it a pass that fails a whole page
    # re-reads the same page forever and never reaches what is behind it.
    created_at_ns: int
    # Semantic facts retained locally for post-acknowledgement recovery. They
    # are intentionally separate from ``payload``, which is Matrix wire data.
    result: Mapping[str, object] | None = None
    event_type: str = "m.room.message"
    # Whether this row has already been offered to the homeserver. Together
    # with the device below it answers the only question a resend needs: can
    # the frozen transaction ID still collapse onto the event a previous
    # attempt produced?
    attempted: bool = False
    # An obsolete delivery stays as an identity tombstone so late work cannot
    # cross into a newer membership, but recovery never sends it again.
    retired: bool = False
    # A definitive refusal of this immutable payload. Unlike retirement, this
    # records a delivery failure rather than an obsolete membership identity.
    permanent_failure_reason: str | None = None
    # The device that offered it, or None when none is recorded. A Matrix
    # transaction ID deduplicates within one device, so a row attempted by a
    # device this process is no longer logged in as carries an ID the
    # homeserver would accept as new.
    sending_device_id: str | None = None
    # Set on rows that write an agent or team reply: the rows of one reply
    # are sent in ``reply_sequence`` order, across all of its delivery ids.
    reply_id: str | None = None
    span_id: str | None = None
    reply_sequence: int | None = None
    # What the row's acknowledgement and late edit target need; never sent.
    reply_row: ReplyRowFacts | None = None
    # An earlier create must bind the edit target before this row can be claimed.
    edit_target_pending: bool = False
    response_intent: Mapping[str, Any] | None = None

    @property
    def permanently_failed(self) -> bool:
        """Return whether this immutable payload has a terminal refusal."""
        return self.permanent_failure_reason is not None

    @property
    def single_event_revision_id(self) -> str | None:
        """Identify the acknowledged write only when the frozen output has no continuation events."""
        if (
            self.payload is None
            or self.retired
            or self.permanently_failed
            or (self.result is not None and self.result.get(MATRIX_SEGMENT_PAYLOADS_RESULT_KEY, []) != [])
        ):
            return None
        return self.acknowledged_event_id

    @property
    def resolved(self) -> bool:
        """Return whether delivery was acknowledged, permanently refused, or retired."""
        return self.acknowledged_event_id is not None or self.permanently_failed or self.retired

    @property
    def has_interactive_prompt(self) -> bool:
        """Return whether this frozen payload carries an interactive prompt."""
        return self.payload is not None and INTERACTIVE_PROMPT_KEY in self.payload


@dataclass(frozen=True, slots=True)
class UnreadableMatrixDelivery:
    """Durable delivery debt whose frozen payload cannot be decoded."""

    delivery_id: str
    stage: WriteStage
    room_id: str
    created_at_ns: int
    error: str


@dataclass(frozen=True, slots=True)
class ResponseRecoveryState:
    """One consistent snapshot of a response's durable ownership or termination."""

    pending_sources: tuple[bool, ...]
    final_delivery: MatrixDelivery | None
    sources_settled_by_departure: bool
    redacted_sources: tuple[bool, ...]
    turn_records: tuple[TurnRecord | None, ...]
    # The newest reply answering the sources, which owns an AI turn's outcome.
    reply: Reply | None = None


@dataclass(frozen=True, slots=True)
class FinalAnswerEnqueue:
    """A recorded non-AI FINAL answer and the journal sources its enqueue handed to the outbox."""

    transaction_id: str
    settled_event_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DeliveryAcknowledgement:
    """What one delivery's row names afterwards, and what binding it committed.

    Two processes can send the same frozen transaction ID from the same
    device; Matrix deduplicates and hands both callers the *same* event ID,
    while only one conditional update binds the row, and only that binding
    completes the turn the delivery answers.
    """

    # The event the row names now: this call's if it bound the row, the
    # winner's if it did not, and ``None`` when there is no row left to name
    # one. Membership fences retain rows as retired identity tombstones.
    settled_event_id: str | None
    # Work a reply row's acknowledgement left for after the commit, such as
    # cancelling a span a Stop that waited for this event now reaches.
    reply_effects: tuple[PostCommitEffect, ...] = ()


@dataclass(frozen=True, slots=True)
class PermanentDeliveryFailure:
    """What recording one definitive refusal of a delivery decided."""

    # The event a concurrent acknowledgement bound, which wins over the refusal.
    acknowledged_event_id: str | None = None
    # Work refused reply rows left for after the commit.
    reply_effects: tuple[PostCommitEffect, ...] = ()
