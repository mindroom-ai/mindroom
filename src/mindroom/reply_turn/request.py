"""The request one reply turn runs, and the helpers every owner of its locked lifecycle shares."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from mindroom.authorization import is_sender_allowed_for_entity_replies_in_room
from mindroom.constants import ATTACHMENT_IDS_KEY
from mindroom.event_journal.models import WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX
from mindroom.matrix.typing import typing_indicator
from mindroom.mid_turn import MidTurnMode
from mindroom.owner_run_options import OwnerRun, owner_run_invocation
from mindroom.response_sources import ResponseSources
from mindroom.turn_record import SourceDisposition

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping, Sequence

    import nio

    from mindroom.active_runs import ActiveRunPublisher
    from mindroom.agent_modes import AgentMode
    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.config.main import Config
    from mindroom.config.participation import ParticipationConfig
    from mindroom.constants import RuntimePaths
    from mindroom.contacts.store import ContactRecord, SideName
    from mindroom.dispatch_source import ScheduledHistoryBudget
    from mindroom.hooks.context import MessageEnvelope
    from mindroom.hooks.types import EnrichmentItem
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.media_inputs import MediaInputs
    from mindroom.participation import ParticipationGate
    from mindroom.response_lifecycle import QueuedHumanNoticeReservation
    from mindroom.response_payload_preparation import ResponsePayloadPreparation
    from mindroom.timing import DispatchPipelineTiming
    from mindroom.tool_jobs.conversation_key import ConversationKey
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.turn_record import SourceEventRevision
    from mindroom.turn_store import SourcePreparation

__all__ = [
    "PreparedResponseRuntime",
    "ResponseRequest",
    "correlation_id_for_request",
    "merge_response_extra_content",
    "reply_authorization_entity_names",
    "requester_remains_authorized",
    "response_typing_indicator",
]


def merge_response_extra_content(
    extra_content: Mapping[str, Any] | None,
    attachment_ids: Sequence[str] | None,
) -> dict[str, Any] | None:
    """Return completed response metadata with optional attachment IDs, without modifying the input."""
    if not attachment_ids:
        return dict(extra_content) if extra_content is not None else None
    return {**(extra_content or {}), ATTACHMENT_IDS_KEY: list(attachment_ids)}


def reply_authorization_entity_names(
    config: Config,
    owner_entity_name: str,
    team_member_names: Sequence[str],
) -> tuple[str, ...]:
    """Return the policy entities governing one agent or team execution."""
    if owner_entity_name in config.teams:
        return (owner_entity_name,)
    return tuple(dict.fromkeys((owner_entity_name, *team_member_names)))


def requester_remains_authorized(
    requester_id: str,
    room_id: str,
    *,
    owner_entity_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    membership_index: AgentReplyMembershipIndex,
    reply_entity_names: Sequence[str] = (),
) -> bool:
    """Recheck one requester under serialized ownership with resolved membership."""
    return is_sender_allowed_for_entity_replies_in_room(
        requester_id,
        reply_authorization_entity_names(config, owner_entity_name, reply_entity_names),
        config,
        room_id,
        runtime_paths,
        membership_index,
        require_resolved_membership=True,
    )


@dataclass(frozen=True)
class ResponseRequest:
    """Typed carrier for one response lifecycle request."""

    thread_history: Sequence[ResolvedVisibleMessage]
    prompt: str
    response_envelope: MessageEnvelope
    sources: ResponseSources
    participation: ParticipationConfig | None = None
    disposition: SourceDisposition | None = None
    mention_names: tuple[str, ...] = ()
    goal_open: bool = False
    recovered_owner_run: OwnerRun | None = None
    # Runs once ``participation`` approves this reply, before it shows anything.
    on_participation_approved: Callable[[], Awaitable[None]] | None = None
    member_display_names: Mapping[str, str] = field(default_factory=dict)
    model_prompt: str | None = None
    # The event this response was dispatched to write over: the answer an edit
    # regenerates or an approval resumes, or a selection's acknowledgement.
    # Once claimed, the span's reply names the event instead.
    existing_event_id: str | None = None
    # Set when an edit regenerates the reply at ``existing_event_id``.
    edit_regeneration: bool = False
    # The span an interactive selection's acknowledgement created, which this answer adopts.
    interactive_span_id: str | None = None
    # Set for a follow-up: the conversation whose ended background jobs it reports in a new reply.
    follow_up_key: ConversationKey | None = None
    follow_up_prompt_folded: bool = False
    user_id: str | None = None
    media: MediaInputs | None = None
    attachment_ids: tuple[str, ...] | None = None
    correlation_id: str | None = None
    # The turn's own ID, which its hooks and tool calls carry; unlike the correlation ID, no other turn shares it.
    turn_id: str = field(default_factory=lambda: uuid4().hex)
    matrix_run_metadata: Mapping[str, Any] | None = None
    recovered_model_calls: int = 0
    participating_agent_names: tuple[str, ...] = ()
    transient_enrichment_items: tuple[EnrichmentItem, ...] = ()
    member_enrichment_items: tuple[EnrichmentItem, ...] = ()
    system_enrichment_items: tuple[EnrichmentItem, ...] = ()
    requires_model_history_refresh: bool = False
    scheduled_history_budget: ScheduledHistoryBudget | None = None
    history_boundary_event_id: str | None = None
    # The person's messages a route names, which the prompt holds: the thread's copy of each is no history beside it.
    prompt_source_event_ids: tuple[str, ...] = ()
    # The locked refresh verified the route names only ordinary messages from the requester.
    routed_requester_reply: bool = False
    scheduled_model: str | None = None
    # Audit attribution for a silent wake or an eligible visible automation's no-report answer.
    silent_schedule: dict[str, str] | None = None
    payload_preparation: ResponsePayloadPreparation | None = None
    # A threaded question supplies history even if the selection's reply is delivered at room level.
    selection_thread_id: str | None = None
    current_timestamp_ms: float | None = None
    current_prompt_is_structured: bool = False
    mid_turn_mode: MidTurnMode = MidTurnMode.AUTO
    # Override which events show that this response waits, without changing which sources it owns.
    visible_event_ids: tuple[str, ...] | None = None
    # Room-scope dispatch can leave the batching lane once the runner acquires or queues on the thread lock.
    on_lifecycle_reserved: Callable[[], None] | None = None
    # A lane that plans turns in one conversation waits until the response holds the lock and passes authorization.
    on_lifecycle_lock_acquired: Callable[[], None] | None = None
    # This turn's own queued-human notices, held across pre-lock dispatch until the conversation lock is acquired
    # (or released on early failure/cancellation before lock acquisition).
    notices: tuple[QueuedHumanNoticeReservation, ...] = ()
    # The source revisions that chose this response before any locked history retry.
    source_event_revisions: Mapping[str, SourceEventRevision] | None = None
    # Which sources became terminal while the request waited for its lock: deleted, or answered elsewhere.
    prepare_source_turn: Callable[[Sequence[ResolvedVisibleMessage]], Coroutine[Any, Any, SourcePreparation]] | None = (
        None
    )
    # Runs once the turn claimed its reply, before the response is prepared: an edit prunes the history it
    # replaces only then, so a Stop that refuses the claim leaves that history whole.
    on_reply_claimed: Callable[[], Awaitable[None]] | None = None
    pipeline_timing: DispatchPipelineTiming | None = None
    # The contact and side of a contact turn, read once when the turn starts: everything the turn shows and offers
    # follows it, so a contact removed while the turn runs still hides its final reply and its errors, and a turn
    # whose contact was already removed runs nothing.
    contact: tuple[ContactRecord, SideName] | None = None
    # When the turn was requested, before its run started; budgets date the reply's cost by it.
    requested_at: datetime = field(default_factory=lambda: datetime.now(UTC), compare=False)

    rerun_of_event_id: str | None = None

    def __post_init__(self) -> None:
        """Require the envelope to name the source driving this response."""
        if not isinstance(self.sources, ResponseSources):
            message = "ResponseRequest requires ResponseSources"
            raise TypeError(message)
        if self.sources.pending_event_ids[0] != self.response_envelope.source_event_id:
            message = "ResponseRequest first pending event must equal the envelope source event"
            raise ValueError(message)

    @property
    def workflow_control_follow_up(self) -> bool:
        """Whether this turn owes a workflow decision instead of a job wake."""
        return self.response_envelope.source_event_id.startswith(WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX)

    @property
    def requires_model_loop(self) -> bool:
        """Whether this reply must use the model loop rather than a saved workflow."""
        return (
            self.owner_run is not None
            or self.disposition in {SourceDisposition.GOAL, SourceDisposition.GOAL_RESUME}
            or self.response_envelope.origin.restrictions.no_tools
        )

    @property
    def has_queued_edit(self) -> bool:
        """The gate selected a direct edit, not an edit resolved by a route."""
        return bool(self.source_event_revisions and not self.prompt_source_event_ids)

    @property
    def can_refresh_route(self) -> bool:
        """A routed payload still needs to select its authorized revision under the lock."""
        return self.payload_preparation is not None and bool(self.prompt_source_event_ids)

    @property
    def owner_run_invocation(self) -> str:
        """Name the exact turn that may start or recover an owner run."""
        sources = self.sources
        if self.edit_regeneration and self.disposition is SourceDisposition.GOAL:
            # An edit has its own pending event, but revises the original delivery's objective.
            sources = replace(sources, pending_event_ids=sources.logical_source_event_ids)
        return owner_run_invocation(sources.delivery_id, self.matrix_run_metadata)

    @property
    def owner_run(self) -> OwnerRun | None:
        """Return the authorized projection only when it matches this invocation."""
        if self.recovered_owner_run is not None and self.recovered_owner_run.invocation == self.owner_run_invocation:
            return self.recovered_owner_run
        return None

    @property
    def room_id(self) -> str:
        """Return the canonical response room."""
        return self.response_envelope.target.room_id

    @property
    def reply_to_event_id(self) -> str | None:
        """Return the canonical event this response answers."""
        return self.response_envelope.target.reply_to_event_id

    @property
    def thread_id(self) -> str | None:
        """Return the canonical resolved response thread root."""
        return self.response_envelope.target.resolved_thread_id

    @property
    def has_media(self) -> bool:
        """Count prepared media as well as any deferred attachment registration."""
        return bool(
            self.attachment_ids
            or (self.media is not None and self.media.has_any())
            or (self.payload_preparation is not None and self.payload_preparation.payload_inputs.has_media),
        )

    @property
    def allows_no_report(self) -> bool:
        """Whether this origin may end without an answer: a silent wake or a contact turn."""
        return self.response_envelope.origin.silent or self.contact is not None

    @property
    def unattended(self) -> bool:
        """Whether progress belongs to an automation rather than a waiting requester."""
        return self.response_envelope.origin.silent or self.silent_schedule is not None

    @property
    def progress_requester_id(self) -> str | None:
        """Use human presence for ordinary replies, not for unattended automation."""
        return None if self.unattended else self.user_id


def correlation_id_for_request(request: ResponseRequest) -> str:
    """Resolve the correlation id for one request."""
    return request.correlation_id or request.reply_to_event_id or request.response_envelope.source_event_id


def _response_typing_log_context(
    request: ResponseRequest,
    *,
    response_run_id: str | None,
) -> dict[str, object]:
    """Return the stable response attribution shared by one typing lease."""
    target = request.response_envelope.target
    return {
        **target.log_context,
        "agent_id": request.response_envelope.agent_name,
        "requester_id": request.response_envelope.requester_id,
        "session_id": target.session_id,
        "reply_to_event_id": target.reply_to_event_id,
        "correlation_id": correlation_id_for_request(request),
        "response_run_id": response_run_id,
    }


@asynccontextmanager
async def response_typing_indicator(
    client: nio.AsyncClient,
    request: ResponseRequest,
    *,
    response_run_id: str | None,
    participation: ParticipationGate | None = None,
    contact_receipt: Callable[[], Awaitable[None]] | None = None,
    active_runs: ActiveRunPublisher | None = None,
) -> AsyncIterator[None]:
    """Expose typing only for ordinary visible replies, even when a silent turn publishes progress.

    A contact turn, quiet as it is, sends ``contact_receipt`` instead, once its participation lets it become visible,
    unless it runs from a silent wake, whose hidden trigger nobody waits on.
    """
    if request.response_envelope.origin.silent or (request.contact is not None and contact_receipt is None):
        yield
        return

    lease_cm = (
        active_runs.track(request.room_id, request.thread_id, active=False)
        if active_runs is not None and request.contact is None
        else nullcontext()
    )
    async with lease_cm as lease:

        @asynccontextmanager
        async def show_progress() -> AsyncIterator[None]:
            if request.contact is not None and contact_receipt is not None:
                await contact_receipt()
                yield
                return
            async with (
                active_runs.activate(lease) if active_runs is not None and lease is not None else nullcontext(),
                typing_indicator(
                    client,
                    request.room_id,
                    log_context=_response_typing_log_context(request, response_run_id=response_run_id),
                ),
            ):
                yield

        if participation is None:
            async with show_progress():
                yield
            return
        finished = asyncio.Event()

        async def approved_progress() -> None:
            if await participation.wait_for_approval():
                async with show_progress():
                    await finished.wait()

        task = asyncio.create_task(approved_progress())
        try:
            yield
        finally:
            finished.set()
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


@dataclass(frozen=True)
class PreparedResponseRuntime:
    """Resolved runtime context shared by streaming and non-streaming responses."""

    media_inputs: MediaInputs
    model_prompt: str
    active_model_name: str
    show_tool_calls: bool
    tool_context: ToolRuntimeContext
    participation: ParticipationGate | None = None
    budget_fallback_from: str | None = None
    planned_agent_mode: AgentMode | None = None
    routing_metadata: dict[str, Any] | None = None
