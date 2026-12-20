"""Prepare, generate, and deliver agent and team turns under their conversation's lock."""

from __future__ import annotations

import asyncio
import time
from collections import ChainMap
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NoReturn
from uuid import NAMESPACE_URL, uuid4, uuid5

from mindroom import reply_lifecycle as rl
from mindroom.agent_modes import resolve_agent_mode
from mindroom.agent_run_context import append_knowledge_availability_enrichment
from mindroom.ai import stream_agent_response
from mindroom.ai_policy import entity_ai_policy_scope
from mindroom.ai_run_metadata import (
    ai_run_extra_content_from_metadata,
    build_streaming_ai_run_metadata_content,
    model_payload,
    streaming_ai_run_content,
)
from mindroom.ai_runtime import reply_ended_for_follow_up
from mindroom.approval.response import continuation_response_kind, continuation_target
from mindroom.authorization import ReplyMembershipPendingError
from mindroom.background_tasks import run_blocking_until_complete, run_coroutine_until_complete
from mindroom.bot_runtime_view import RunPhase
from mindroom.cancellation import USER_STOP_CANCEL_MSG, classify_cancel_source, current_task_is_process_shutdown
from mindroom.config.judgment_resolution import cold_cache
from mindroom.config.resolution import entity_timezone, show_reasoning, show_tool_calls
from mindroom.contacts.turns import contact_kickoff_item, contact_room, contact_turn_instructions, contact_turn_tools
from mindroom.conversation_resolver import DegradedThreadHistoryError, read_fresh_thread_history
from mindroom.conversation_state_writer import ReplySession
from mindroom.delegation.background import carried_job_cost
from mindroom.dispatch_source import is_automation_source_kind
from mindroom.entity_resolution import entity_identity_registry, persisted_bot_user_ids
from mindroom.error_handling import log_reply_error, model_error_labels
from mindroom.event_journal.models import WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX, EventKind
from mindroom.final_delivery import (
    AwaitingApproval,
    Cancelled,
    Completed,
    Failed,
    FailureCause,
    FinalDeliveryOutcome,
    Suppressed,
    Suppression,
    TurnProgress,
    model_call_limit_notice,
)
from mindroom.goal_admission import admit_goal, goal_start_refusal
from mindroom.history.manual import resolve_manual_compaction_plan
from mindroom.history.reply_compactions import ReplyCompactionLifecycle, ReplyCompactions
from mindroom.history.runtime import compact_scope_now
from mindroom.history.session_context import load_scope_session, load_scrubbed_scope_session
from mindroom.history.storage import has_queued_force_compaction, read_scope_state
from mindroom.history.turn_recorder import TurnRecorder
from mindroom.hooks.authored import authored_offer_registry, offer_authored_turn
from mindroom.hooks.execution import bot_judgment_observation
from mindroom.judgment.cold_cache import idle_seconds_before_turn, select_cold_cache_model
from mindroom.llm.message_meta import EMPTY_META, MessageMeta
from mindroom.matrix.conversation_hydration import ConversationReadError
from mindroom.matrix.guarded_rooms import allowed_send, guarded_room
from mindroom.matrix.presence import should_use_streaming
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT, TurnOutput
from mindroom.matrix.thread_forks import fork_parent_scopes
from mindroom.matrix_content_keys import (
    COMPACTIONS_CONTENT_KEY,
    RESOLVED_IN_TURN_KEY,
    STREAM_STATUS_KEY,
    STREAM_STATUS_PENDING,
    collapsed_reply_content,
)
from mindroom.message_target import MessageTarget
from mindroom.mid_turn_judgment import create_mid_turn_gate
from mindroom.orchestration.runtime import log_cancelled_response
from mindroom.owner_run_options import can_offer_goal_start
from mindroom.participation import ParticipationGate
from mindroom.participation_judgment import create_participation_decider, live_participation_settings
from mindroom.post_response_effects import ResponseOutcome
from mindroom.providers import registry as provider_registry
from mindroom.reply_presentation import AGENT_PLACEHOLDER, TEAM_PLACEHOLDER, Presentation
from mindroom.reply_scope import (
    ClaimRefused,
    ReplyWriteRefusedError,
    SpanHandle,
    current_reply_event_id,
    current_slot,
    current_span,
    current_span_stopped,
    initial_write,
    release_decision,
    suppress_decision,
    terminal_source_decision,
)
from mindroom.reply_turn.enrichment import (
    interrupted_attempt_model_prompt,
    matrix_message_target_item,
    merge_fork_parent_display_names,
    prepare_memory_and_model_context,
    thread_fork_item,
    with_matrix_message_target,
    with_silent_schedule_delivery,
)
from mindroom.reply_turn.locked_turn import (
    DECLINED,
    LockedTurns,
    ReplyTurnDeps,
    existing_event,
    existing_event_id,
    participation_silence,
)
from mindroom.reply_turn.request import (
    PreparedResponseRuntime,
    ResponseRequest,
    correlation_id_for_request,
    merge_response_extra_content,
    requester_remains_authorized,
    response_typing_indicator,
)
from mindroom.reply_turn.workflow import stream_workflow_reply
from mindroom.requester_identity import is_human_requester_id
from mindroom.response_sources import Owned, ResponseSources, SourceFate, Unclaimed, UnclaimedReason
from mindroom.response_turn import (
    PausedAttempt,
    ResponsePausedForApproval,
    ResponseTurnContext,
    TurnSinks,
    collect_streamed_response_content,
)
from mindroom.room_activity.note import room_activity_context_message
from mindroom.room_tree.note import with_room_tree
from mindroom.run_metadata_keys import (
    AI_RUN_METADATA_KEY,
    AUTOMATION_ORIGIN_RUN_METADATA_KEY,
    CONTINUED_RUNS_METADATA_KEY,
    HOOK_SOURCE_RUN_METADATA_KEY,
    MATRIX_SOURCE_EVENT_IDS_METADATA_KEY,
    TURN_INTENT_RUN_METADATA_KEY,
)
from mindroom.run_telemetry import TurnTelemetry
from mindroom.runtime_resolution import resolve_agent_storage
from mindroom.scheduling.scheduled_run_records import record_silent_schedule_started_if_needed
from mindroom.teams.envelope import TeamTurnSpec, team_response_stream
from mindroom.teams.formation import select_ad_hoc_team_mode
from mindroom.teams.members import allow_direct_private_team_agents
from mindroom.teams.spec import TeamMode
from mindroom.thread_models import set_thread_model_override
from mindroom.timing import bind_reply_pipeline_timing, timed
from mindroom.tool_jobs.conversation import unheld_jobs
from mindroom.tool_jobs.follow_ups import (
    follow_up_envelope,
    follow_up_jobs,
    follow_up_key,
    follow_up_turn_restrictions,
)
from mindroom.tool_jobs.instances import get_background_runtime
from mindroom.tool_jobs.runtime import saved_jobs
from mindroom.tool_system.agent_tools import room_turn_offers
from mindroom.tool_system.context_bound_streams import closing_async_stream
from mindroom.tool_system.events import CollectedStreamPresentation
from mindroom.tool_system.runtime_context import live_config_context, tool_runtime_context
from mindroom.turn_model import (
    ModelScope,
    TeamTurnModelSelection,
    TurnBudget,
    TurnModel,
    resolve_team_turn_models,
    resolve_turn_model,
)
from mindroom.turn_origin import SenderKind, TurnIntent
from mindroom.turn_plan import has_turn_planners, resolve_turn_plan
from mindroom.turn_record import FixedReply, RevisionSnapshotChangedError, SourceDisposition
from mindroom.turn_restrictions import TurnRestrictions, restamp_derived_turn_restrictions
from mindroom.usage.turn import with_prior_usage
from mindroom.usage.turn_storage import prior_provider_calls

from .delivery_gateway import (
    FinalDeliveryRequest,
    MatrixCompactionLifecycle,
    ResponseIdentity,
    SendTextRequest,
    StreamingDeliveryRequest,
)
from .media_inputs import MediaInputs
from .response_activity import ActiveResponseIdentity
from .response_admission import ResponseAdmissionRefusedError, admitted_response_decision

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Sequence
    from contextlib import AbstractAsyncContextManager

    from mindroom.active_runs import ActiveRunPublisher
    from mindroom.agent_cli.cli_approval_waits import CliWaiters
    from mindroom.approval.continuation_runner import ApprovalContinuationRunner
    from mindroom.config.cold_cache import ColdCacheConfig
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.event_journal.models import JournalEvent
    from mindroom.history.types import CompactionLifecycle, HistoryScope
    from mindroom.hooks.authored_types import AuthoredTurn
    from mindroom.hooks.registry import HookRegistry
    from mindroom.hooks.types import EnrichmentItem
    from mindroom.knowledge.search import AgentKnowledge
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.mid_turn import MidTurnGate
    from mindroom.post_response_effects import PostResponseEffectsDeps
    from mindroom.reply_turn.inbox import InboxResponses
    from mindroom.response_turn import CompletedAttempt
    from mindroom.tool_jobs.conversation_key import ConversationKey
    from mindroom.tool_system.events import StreamInputChunk, ToolTraceEntry
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.turn_origin import TurnOrigin

    from .response_lifecycle import (
        ResponseLifecycleCoordinator,
    )

__all__ = ["ResponseRunner"]

# How many restarts may cut one turn short before its replay stops continuing from the stopped attempts' own messages.
_NATIVE_RECOVERY_LIMIT = 2
_COMPACTION_DEFERRED = "Couldn't compact now. Try /compact again later."


def _paused_with_committed_presentation(
    error: ResponsePausedForApproval,
    *,
    show_tool_calls: bool,
    silent: bool = False,
) -> PausedAttempt:
    """Attach the canonical state of the last acknowledged update and the body that was shown."""
    if error.presentation is None:
        return error.paused
    if silent and not show_tool_calls and error.paused.response_presentation_state and not error.paused.response_text:
        # The settled team pause is empty; an older stream acknowledgement must not fill it again.
        return error.paused
    if show_tool_calls:
        tool_trace = error.presentation.tool_trace
        presentation_state = error.presentation.state or {}
    else:
        tool_trace = error.paused.tool_trace
        presentation_state = error.paused.response_presentation_state
    return replace(
        error.paused,
        response_text=error.presentation.response_text,
        acknowledged_response_text=error.presentation.acknowledged_body,
        tool_trace=tool_trace,
        response_presentation_state=presentation_state,
    )


def _has_stopped_work() -> bool:
    """Whether this attempt continues below visible stopped work."""
    handle = current_span()
    return handle is not None and bool(handle.stopped_work())


def _thread_resolved_in_turn(tool_context: ToolRuntimeContext) -> bool:
    """Return whether this turn resolved its target thread."""
    thread_id = tool_context.target.resolved_thread_id
    return thread_id is not None and thread_id in tool_context.resolved_thread_ids


def _shows_placeholder(request: ResponseRequest) -> bool:
    """Return whether the event this response writes over is a placeholder rather than an answer."""
    return existing_event(request)[1]


def _queue_ordinary_prompt_title(request: ResponseRequest) -> None:
    if request.queue_prompt_title is not None:
        request.queue_prompt_title()


def _turn_run_metadata(request: ResponseRequest) -> dict[str, Any]:
    """Record what started this turn, so stored runs show which automation asked or that MindRoom wrote the prompt.

    The turn recorder gets it too, so a turn stopped before its run starts keeps it.
    """
    envelope = request.response_envelope
    recorded = {**(request.matrix_run_metadata or {}), TURN_INTENT_RUN_METADATA_KEY: envelope.origin.intent.value}
    if envelope.hook_source is not None:
        recorded[HOOK_SOURCE_RUN_METADATA_KEY] = envelope.hook_source
    if (automation_origin := envelope.origin.effective_automation_origin) is not None:
        recorded[AUTOMATION_ORIGIN_RUN_METADATA_KEY] = automation_origin
    if envelope.origin.restrictions.no_tools:
        restamp_derived_turn_restrictions(recorded, envelope.origin.restrictions)
    return recorded


def _request_fork_parent_scopes(
    request: ResponseRequest,
    target: MessageTarget,
) -> frozenset[tuple[str, str]]:
    """Return vetted fork parent ``(room_id, thread_id)`` scopes loaded in ``request.thread_history``."""
    if target.resolved_thread_id is None:
        return frozenset()
    return fork_parent_scopes(
        request.thread_history,
        target.resolved_thread_id,
        room_id=target.room_id,
    )


def _mid_turn_for_request(
    request: ResponseRequest,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    on_defer: Callable[[str, str], Awaitable[None]] | None,
    config_provider: Callable[[], Config] | None = None,
) -> MidTurnGate | None:
    """Treat deferred attachment registration as incomplete judgment context too."""
    has_media = request.has_media
    gate = create_mid_turn_gate(
        config,
        runtime_paths,
        request.response_envelope,
        prompt=request.prompt,
        has_media=has_media,
        on_defer=on_defer,
        config_provider=config_provider,
    )
    if gate is None:
        return None
    # The ingress history may be stale until this response acquires the lock.
    gate.bind_conversation_context(None)
    # A regeneration replaces an answer that may show, even one whose event Matrix has not acknowledged yet.
    if (request.existing_event_id or request.edit_regeneration) and not _shows_placeholder(request):
        gate.visible_response_text = None
    return gate


def _participation_for_request(
    request: ResponseRequest,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    config_provider: Callable[[], Config] | None = None,
) -> ParticipationGate | None:
    """Own one participation decision from locked preparation through delivery."""
    initial_participation = request.participation
    if initial_participation is None:
        return None
    agent_name = request.response_envelope.agent_name
    gate = ParticipationGate(
        instructions=initial_participation.instructions,
        on_approved=request.on_participation_approved,
    )
    if config_provider is not None:
        gate.live_instructions = lambda: (
            settings.instructions
            if (settings := live_participation_settings(initial_participation, config, config_provider(), agent_name))
            is not None
            else None
        )
    if request.existing_event_id is not None:
        gate.approve_existing_response()
    else:
        gate.decider = create_participation_decider(
            initial_participation,
            config,
            runtime_paths,
            agent_name=agent_name,
            config_provider=config_provider,
        )
    return gate


def _noop_activate_run(_participation: ParticipationGate | None) -> None:
    pass


def _approve_continued_reply(participation: ParticipationGate | None, request: ResponseRequest) -> None:
    """A claim that continued a reply already showing this turn's answer needs no new participation decision."""
    if participation is not None and existing_event_id(request) is not None:
        participation.approve_existing_response()


async def _normalize_late_stopped_reply(
    request: ResponseRequest,
    participation: ParticipationGate | None,
) -> tuple[ResponseRequest, ParticipationGate | None]:
    """Apply a late-latched Steer/judge stop under the lock after turn admission succeeds."""
    if not any(notice.stopped_reply for notice in request.notices):
        return request, participation
    if request.payload_preparation is not None and not request.payload_preparation.dispatch.stopped_reply:
        request = replace(
            request,
            payload_preparation=replace(
                request.payload_preparation,
                dispatch=replace(request.payload_preparation.dispatch, stopped_reply=True),
            ),
        )
    if request.participation is not None:
        on_approved = participation.on_approved if participation is not None else None
        request = replace(request, participation=None, on_participation_approved=None)
        participation = None
        if on_approved is not None:
            await on_approved()
    return request, participation


class _PostLockRequestPreparationError(RuntimeError):
    """Raised when post-lock request preparation fails before generation starts.

    It only escapes a claimed reply, whose records then own the failure notice.
    """

    def __init__(self, message: str = "Post-lock request preparation failed") -> None:
        super().__init__(message)


def _raise_if_process_shutdown() -> None:
    """Restore process cancellation when generation code consumed it."""
    if current_task_is_process_shutdown():
        raise asyncio.CancelledError


@dataclass(frozen=True, slots=True)
class _TerminalClaimedSource:
    """Signal that a claimed turn's source became terminal inside a registered child task."""

    source_deleted: bool


def _reraise_preparation_error(
    error: Exception,
    *,
    show_on_reply: bool = True,
    retry_selection_history: bool = False,
) -> NoReturn:
    """Wrap terminal preparation errors so the claimed reply shows and settles them."""
    if (
        not show_on_reply
        or (retry_selection_history and isinstance(error, ConversationReadError))
        or isinstance(
            error,
            (
                ReplyMembershipPendingError,
                RevisionSnapshotChangedError,
                ResponseAdmissionRefusedError,
                _PostLockRequestPreparationError,
            ),
        )
    ):
        raise error
    raise _PostLockRequestPreparationError from error


def _raise_if_stopped(handle: SpanHandle | None) -> None:
    if handle is not None and handle.stopped():
        raise asyncio.CancelledError(USER_STOP_CANCEL_MSG)


@dataclass(frozen=True)
class _TeamResponseRequest:
    """The team-specific inputs of one team response request."""

    member_names: tuple[str, ...]
    team_mode: str


@dataclass(frozen=True)
class _LockedTurn:
    """One admitted agent or team turn, prepared: everything its generation and settlement read.

    ``request`` is the turn's request as admitted, locked to the target its reply answers in; the stream reads the
    model-facing history and prompt from its own turn context.
    """

    request: ResponseRequest
    response_kind: Literal["ai", "team"]
    history_scope: HistoryScope
    execution_identity: ToolExecutionIdentity
    runtime: PreparedResponseRuntime
    run_id: str
    # The entity's response stream for one generation, given the runtime the turn delivers with, the room's live
    # replies, its compaction lifecycle, and what the turn writes back.
    stream: Callable[
        [PreparedResponseRuntime, set[str], CompactionLifecycle | None, TurnSinks],
        AsyncIterator[StreamInputChunk],
    ]
    post_response_deps: Callable[[], PostResponseEffectsDeps]
    replaces_text: bool = False
    team_member_names: tuple[str, ...] = ()
    team_mode: str | None = None
    collect_only: bool = False
    authored_turn: AuthoredTurn | None = None


@dataclass(frozen=True)
class _AuthoredFixed:
    request: ResponseRequest
    reply: FixedReply
    turn: AuthoredTurn


def _skill_learning_enabled(config: Config, agent_name: str) -> bool:
    agent = config.agents.get(agent_name)
    return agent is not None and agent.skill_learning.enabled


def _requested_by_a_person(origin: TurnOrigin, config: Config, runtime_paths: RuntimePaths) -> bool:
    """Whether a person requested a non-draft turn that can trigger a skill review."""
    return (
        origin.requester_kind == SenderKind.USER
        and origin.intent in (TurnIntent.USER_MESSAGE, TurnIntent.ROUTER_HANDOFF)
        and not is_automation_source_kind(origin.source_kind)
        and origin.effective_automation_origin is None
        and not origin.restrictions.no_tools
        and origin.requester_id not in persisted_bot_user_ids(runtime_paths)
        and is_human_requester_id(origin.requester_id, config, runtime_paths)
    )


@dataclass
class ResponseRunner:
    """Prepare, generate, and deliver an agent or team turn under its conversation's lock.

    Its collaborators are built beside it: the locked turns it settles through, the approval continuation runner a
    paused turn hands over to, the inbox that owns detached responses, and the conversation locks they all share.
    """

    locked: LockedTurns = field(repr=False)
    approvals: ApprovalContinuationRunner = field(repr=False)
    inbox: InboxResponses = field(repr=False)
    lifecycle_coordinator: ResponseLifecycleCoordinator = field(repr=False)
    # Which sources a response waits on in place for a minimal-mode approval.
    cli_waiters: CliWaiters = field(repr=False)
    active_runs: ActiveRunPublisher | None = field(default=None, repr=False)
    prepare_rerun_replay: Callable[[JournalEvent], Awaitable[ResponseRequest | None]] | None = field(
        default=None,
        repr=False,
    )
    # Own count, distinct from the shared gate's process-wide total: callers like
    # the todo-poke idle check ask whether *this* entity is busy.
    _in_flight_response_count: int = field(default=0, init=False)

    @property
    def deps(self) -> ReplyTurnDeps:
        """Return the collaborators every owner of a reply turn shares, which its locked turns hold."""
        return self.locked.deps

    def _turn_budget(self, request: ResponseRequest) -> TurnBudget:
        """Return the budget this request's requester spends."""
        return TurnBudget(
            monitor=self.deps.runtime.orchestrator.budgets,
            requester_id=request.response_envelope.requester_id,
        )

    def _set_span_reply_model(self, model_name: str | None) -> None:
        """Record the active model payload on the running span, if any."""
        if (handle := current_span()) is not None:
            payload = model_payload(self.deps.runtime.config, model_name) if model_name is not None else None
            handle.set_reply_model(payload)

    def _agent_placeholder_model_name(
        self,
        target: MessageTarget,
        *,
        requester_id: str | None,
        explicit: str | None,
    ) -> str:
        """Apply the requester's budget without logging fallback to pick the agent placeholder's model."""
        return resolve_turn_model(
            self.deps.runtime.config,
            self.deps.runtime_paths,
            self._model_scope(target, explicit=explicit),
            TurnBudget(
                monitor=self.deps.runtime.orchestrator.budgets,
                requester_id=requester_id,
                log_fallback=False,
            ),
        ).model_name

    def placeholder_ai_run_content(self, target: MessageTarget, *, requester_id: str | None) -> dict[str, Any]:
        """Return the provisional run metadata of an agent reply's placeholder that another owner sends.

        An interactive selection's acknowledgement is that placeholder, which the answer then edits instead of
        sending its own; it names the model the answer's turn resolves for ``requester_id``.
        """
        if has_turn_planners(self.deps.tool_runtime):
            return {}
        model_name = self._agent_placeholder_model_name(target, requester_id=requester_id, explicit=None)
        return build_streaming_ai_run_metadata_content(self.deps.runtime.config, model_name)

    @property
    def in_flight_response_count(self) -> int:
        """Return the number of active response lifecycles for this entity."""
        return self._in_flight_response_count

    def _show_tool_calls(self) -> bool:
        """Return tool-call visibility for this agent."""
        return show_tool_calls(self.deps.runtime.config, self.deps.agent_name)

    def _turn_show_tool_calls(self) -> bool:
        """Return the tool-call visibility of the current turn: what its reply was claimed with, read once per turn."""
        handle = current_span()
        assert handle is not None, "a turn reads its tool-call visibility once its reply is claimed"
        return handle.base.show_tool_calls

    def _response_skill_review(
        self,
        request: ResponseRequest,
        *,
        session_id: str,
        execution_identity: ToolExecutionIdentity | None,
    ) -> Callable[[str], Coroutine[Any, Any, None]] | None:
        """Stop the conversation's running review, and return a person's response's skill-review handoff.

        A new response stops its running review. A contact turn, which the other side drives, skips reviews.
        """
        config = self.deps.runtime.config
        agent_name = self.deps.agent_name
        if not _skill_learning_enabled(config, agent_name) or request.contact is not None:
            return None
        reviews = self.deps.runtime.orchestrator.skill_reviews
        reviews.cancel(config, agent_name=agent_name, session_id=session_id, identity=execution_identity)
        if not _requested_by_a_person(request.response_envelope.origin, config, self.deps.runtime_paths):
            return None

        async def maybe_review(run_id: str) -> None:
            await reviews.maybe_review(
                self.deps.runtime.config,
                agent_name=agent_name,
                session_id=session_id,
                identity=execution_identity,
                run_id=run_id,
                correlation_id=correlation_id_for_request(request),
            )

        return maybe_review

    def _note_final_delivery_timing(self, request: ResponseRequest, delivery: FinalDeliveryOutcome) -> None:
        """Mark the terminal visible reply and response completion for one delivery."""
        if request.pipeline_timing is not None:
            request.pipeline_timing.mark_first_visible_reply(
                "final",
                substantive=delivery.delivered_substantive_content,
            )
            request.pipeline_timing.mark("response_complete")

    async def _active_response_event_ids(self, room_id: str) -> set[str]:
        """Return the events of one room's replies whose span runs in this bot instance."""
        return set(await self.deps.replies.live_event_ids(room_id))

    def _mid_turn_gate(self, request: ResponseRequest) -> MidTurnGate | None:
        """Bind this reply's judge and acknowledgement to the request it actually answers."""

        async def acknowledge_deferred(key: str, event_id: str) -> None:
            await self.deps.delivery_gateway.send_judgment_reaction(
                turn_id=request.response_envelope.source_event_id,
                room_id=request.room_id,
                event_id=event_id,
                key=key,
                kind="mid_turn_defer",
            )

        return _mid_turn_for_request(
            request,
            self.deps.runtime.config,
            self.deps.runtime_paths,
            # A contact turn shows only its 👀, never a deferral's reaction on the other side's message.
            on_defer=None if request.contact is not None else acknowledge_deferred,
            config_provider=lambda: self.deps.runtime.config,
        )

    async def _run_locked_response_lifecycle(
        self,
        request: ResponseRequest,
        *,
        response_kind: str,
        locked_operation: Callable[[], Awaitable[SourceFate]],
        signal_queued_message: bool = True,
        install_mid_turn_judge: bool = True,
        member_names: Sequence[str] = (),
    ) -> SourceFate:
        """Admit one response, then run it under its conversation's lock; return what it did with its sources."""
        gate = self.deps.runtime.response_admission_gate
        log_context = {"response_kind": response_kind, **request.response_envelope.target.log_context}

        async with admitted_response_decision(
            gate,
            lambda: self.deps.runtime.wait_for_admission_or_shutdown(),
            on_deferred=lambda: self.deps.logger.info("response_deferred_during_replacement", **log_context),
            on_refused=lambda: self.deps.logger.warning("response_refused_after_runtime_replacement", **log_context),
        ):
            if request.follow_up_key is not None and not self.deps.runtime.accepting_work:
                raise ResponseAdmissionRefusedError
            identity = ActiveResponseIdentity(
                responder=(
                    f"team/{self.deps.agent_name}"
                    if self.deps.agent_name in self.deps.runtime.config.teams
                    else self.deps.agent_name
                ),
                requester_id=request.response_envelope.requester_id,
            )
            gate.response_identities.add(identity)
            self._in_flight_response_count += 1
            try:
                # A contact turn reaches its contact room only through sends its message policy approved.
                with (
                    entity_ai_policy_scope(self.deps.runtime.config, self.deps.agent_name, member_names),
                    bot_judgment_observation(
                        self.deps.tool_runtime.hook_context,
                        correlation_id=correlation_id_for_request(request),
                        room_id=request.room_id,
                        thread_id=request.thread_id,
                        turn_id=request.turn_id,
                    ),
                    guarded_room(request.room_id) if request.contact is not None else nullcontext(),
                ):
                    async with self.deps.replies.span_scope():
                        return await self.lifecycle_coordinator.run_locked_response(
                            target=request.response_envelope.target,
                            response_envelope=request.response_envelope,
                            pipeline_timing=request.pipeline_timing,
                            mid_turn_gate=(
                                self._mid_turn_gate(request)
                                if install_mid_turn_judge
                                and not request.can_refresh_route
                                and request.selection_thread_id is None
                                and (request.disposition is None or request.disposition.fixed_reply is None)
                                else None
                            ),
                            locked_operation=lambda: self._run_locked_ending_span(request, locked_operation),
                            signal_queued_message=signal_queued_message and not request.allows_no_report,
                            notices=request.notices,
                            mid_turn_mode=request.mid_turn_mode,
                            # The journal sorts discovery aliases; only the prompt sources retain route order.
                            visible_event_ids=(
                                request.prompt_source_event_ids or None
                                if request.visible_event_ids is None
                                and request.response_envelope.origin.intent is TurnIntent.ROUTER_HANDOFF
                                else request.visible_event_ids
                            ),
                            # Contacts are excluded, and a hosted ad hoc team does not write the host's history.
                            notify_response_finished=request.contact is None
                            and (response_kind != "team" or self.deps.agent_name in self.deps.runtime.config.teams),
                            on_lock_reserved=request.on_lifecycle_reserved,
                            on_lock_wait=self._lock_wait_indicator(request),
                        )
            finally:
                gate.response_identities.remove(identity)
                self._in_flight_response_count -= 1

    def _lock_wait_indicator(
        self,
        request: ResponseRequest,
    ) -> Callable[[], AbstractAsyncContextManager[object]] | None:
        """Show Working only while a visible human reply waits on a busy conversation lock."""
        if (
            self.active_runs is None
            or request.participation is not None
            or request.allows_no_report
            or request.response_envelope.origin.active_human_requester_id is None
        ):
            return None
        return partial(self.active_runs.track, request.room_id, request.thread_id)

    async def _run_locked_ending_span(
        self,
        request: ResponseRequest,
        locked_operation: Callable[[], Awaitable[SourceFate]],
    ) -> SourceFate:
        """Run the locked response, ending a span it left running before the conversation lock is released.

        A claim waiting for the lock must not find that span still current. A preparation failure the span's
        records now show answers the turn; any other error leaves the span released for a retry and propagates.
        """
        target = request.response_envelope.target
        try:
            fate = await self._run_owned_or_locked_response(request, locked_operation=locked_operation)
        except BaseException as error:
            handle = current_span()
            # A process stop leaves the span live for the next bot to take over.
            if handle is not None and not handle.exited and not current_task_is_process_shutdown():
                await run_coroutine_until_complete(
                    self._exit_span_on_error(handle, error, target=target, contact_turn=request.contact is not None),
                )
            if isinstance(error, _PostLockRequestPreparationError) and handle is not None and handle.exited:
                return Owned()
            raise

        handle = current_span()
        if handle is None or handle.exited:
            return fate
        if not current_task_is_process_shutdown():
            self.deps.logger.error("reply_span_left_unended", span_id=handle.span_id, reply_id=handle.reply_id)
            await run_coroutine_until_complete(
                self.deps.delivery_gateway.end_reply_span(handle, release_decision(handle)),
            )
        # The caller must not settle the span's sources: they are pending for retry or takeover.
        return Owned()

    async def _run_owned_or_locked_response(
        self,
        request: ResponseRequest,
        *,
        locked_operation: Callable[[], Awaitable[SourceFate]],
    ) -> SourceFate:
        """Keep executable approval generations inside their response's lifecycle."""
        owned = await self.deps.approval_store.approval_continuation_for_source(
            request.response_envelope.source_event_id,
        )
        if owned is None:
            fate = await locked_operation()
            owned = await self.deps.approval_store.approval_continuation_for_source(
                request.response_envelope.source_event_id,
            )
            if owned is None or owned.state != "ready":
                return fate
        await self.approvals.run_owned_approvals(owned, request=request, target=request.response_envelope.target)
        return Owned()

    async def _exit_span_on_error(
        self,
        handle: SpanHandle,
        error: BaseException,
        *,
        target: MessageTarget,
        contact_turn: bool,
    ) -> None:
        """End a span whose locked response raised before ending it."""
        gateway = self.deps.delivery_gateway
        if isinstance(error, asyncio.CancelledError):
            await gateway.end_interrupted_span(
                handle,
                target,
                ending=Cancelled(classify_cancel_source(error)),
                delivery_started=False,
                contact_turn=contact_turn,
            )
            return
        if isinstance(error, (ReplyMembershipPendingError, RevisionSnapshotChangedError)):
            await gateway.end_reply_span(handle, release_decision(handle, outcome=rl.SpanOutcome.SUPERSEDED))
            return
        if isinstance(error, _PostLockRequestPreparationError):
            cause = error.__cause__ if isinstance(error.__cause__, Exception) else error
            if contact_turn:
                # A contact turn shows nothing in its contact room, not even its failure.
                self.deps.logger.warning("contact_turn_preparation_failed", error=str(cause), **target.log_context)
                await gateway.end_reply_span(handle, suppress_decision(handle))
                return
            confirms = handle.unconfirmed_progress
            now_ns = time.time_ns()
            model_label, provider = model_error_labels(handle.reply_model)
            info = log_reply_error(
                cause,
                self.deps.agent_name,
                runtime_paths=self.deps.runtime_paths,
                model_label=model_label,
                provider=provider,
            )
            error_text = info.plain_text
            error_info = info.to_wire()
            await gateway.end_reply_span(
                handle,
                lambda reply, span: rl.dispatch_failed(
                    rl.confirm_progress(reply, confirms),
                    span,
                    error_text=error_text,
                    error_info=error_info,
                    silent_schedule=handle.silent_schedule,
                    now_ns=now_ns,
                ),
            )
            return
        await gateway.end_reply_span(handle, release_decision(handle))

    async def _claim_reply_span(
        self,
        request: ResponseRequest,
        *,
        history_scope: HistoryScope,
    ) -> ResponseRequest | SourceFate:
        """Claim the reply this request answers, after the first source gate passed.

        A fate means no span opened: the claim was deferred until what blocks it resolves, or another instance took
        the replies over (both keep the sources for their retry), or nothing runs for them, as when the reply already
        answered the edit, a Stop ended it, or a follow-up has nothing left to report.
        """
        slot = current_slot()
        assert slot is not None, "a reply is claimed inside its span scope"
        if request.follow_up_key is not None:
            if not await self._follow_up_due(request):
                return Unclaimed(UnclaimedReason.NOT_DUE)
            request = await self._tighten_follow_up_request(request)
        handle = await self.deps.replies.claim(
            sources=request.sources,
            room_id=request.room_id,
            thread_id=request.thread_id,
            placeholder=TEAM_PLACEHOLDER if history_scope.kind == "team" else AGENT_PLACEHOLDER,
            show_tool_calls=self._show_tool_calls(),
            turn_restrictions=request.response_envelope.origin.restrictions,
            driving_edit_id=request.response_envelope.source_event_id if request.edit_regeneration else None,
            existing_event_id=request.existing_event_id,
            interactive_span_id=request.interactive_span_id,
        )
        if handle is ClaimRefused.NOTHING_TO_RUN:
            self.deps.logger.info(
                "reply_claim_nothing_to_run",
                source_event_id=request.response_envelope.source_event_id,
            )
            return Unclaimed(UnclaimedReason.NOTHING_TO_RUN)
        if isinstance(handle, ClaimRefused):
            # The sources stay pending: the instance that took the replies over
            # replays them, or the resolution of the reply's earlier writes retries them.
            return Owned()
        slot.handle = handle
        handle.silent_schedule = request.response_envelope.origin.silent_reply_metadata(request.silent_schedule)
        if handle.span.kind in {rl.SpanKind.REPLAY, rl.SpanKind.REGENERATION}:
            # The retained answer can include inputs no longer present in the replayed source revision.
            envelope = request.response_envelope
            restrictions = TurnRestrictions.combine((envelope.origin.restrictions, handle.base.turn_restrictions))
            if restrictions != envelope.origin.restrictions:
                request = replace(
                    request,
                    response_envelope=replace(envelope, origin=replace(envelope.origin, restrictions=restrictions)),
                )
        return request

    async def handoff_approval_source(self, source_event_id: str) -> bool | None:
        """Take a source an approval owns out of the journal lane and resume it through this runner's lifecycle.

        ``None`` means no approval owns the source; ``False`` means a response waiting in place for its decision, or the
        resume task tracked here, owns it now.
        """
        continuation = await self.deps.approval_store.approval_continuation_for_source(source_event_id)
        if continuation is None:
            return None
        if not self.cli_waiters.wake((source_event_id,)):
            return False
        resume = self._resume_approval_source(source_event_id)
        try:
            self.inbox.track_inbox_response(
                resume,
                name=f"approval_resume:{continuation.approval_id}:{continuation.generation}",
                recovery_proof_ready=lambda: True,
                room_id=continuation.room_id,
                source_event_ids=continuation.source_event_ids,
            )
        except BaseException:
            resume.close()
            raise
        return False

    async def _resume_approval_source(self, source_event_id: str) -> None:
        """Run the approval that owns a source inside the response lifecycle, before ingress can reinterpret it."""
        continuation = await self.deps.approval_store.approval_continuation_for_source(source_event_id)
        if continuation is None:
            return
        request = self.approvals.approval_response_request(continuation, target=continuation_target(continuation))

        async def ownership_disappeared() -> SourceFate:
            # Reached only when no approval owns the source any more: whoever ended it settled its sources.
            return Owned()

        await self._run_locked_response_lifecycle(
            request,
            response_kind=continuation_response_kind(continuation),
            locked_operation=ownership_disappeared,
            signal_queued_message=False,
            member_names=continuation.team_member_names,
        )

    # What runs each kind of runtime source, looked up on the runner so a kind's handler stays its own method.
    _RUNTIME_SOURCE_HANDLERS: ClassVar[
        dict[EventKind, Callable[[ResponseRunner, JournalEvent], Coroutine[Any, Any, None]]]
    ] = {
        EventKind.JOB_FOLLOW_UP: lambda self, event: self._run_job_follow_up(event),
        EventKind.COMPACTION: lambda self, event: self._run_compaction(event),
        EventKind.TURN_RERUN: lambda self, event: self._run_turn_rerun(event),
    }

    async def handoff_runtime_source(self, event: JournalEvent) -> None:
        """Hand a runtime source to a detached response owner; its reply, or that owner, settles it.

        The dispatcher hands over only a source no live owner holds. One that parked while the dispatcher prepared
        the handoff gets no owner here, so a stop never finds a task it registered after draining began.
        """
        if self.runtime_source_parked(event) or self.inbox.has_live_inbox_response(event.event_id):
            return
        self.inbox.track_inbox_response(
            self._RUNTIME_SOURCE_HANDLERS[event.kind](self, event),
            name=f"{event.kind}:{event.event_id}",
            room_id=event.room_id,
            source_event_ids=(event.event_id,),
            recovery_proof_ready=lambda: True,
        )

    def runtime_source_parked(self, event: JournalEvent) -> bool:
        """Keep new runtime work pending while this generation is not accepting it."""
        if event.kind is EventKind.JOB_FOLLOW_UP:
            return not self.deps.runtime.accepting_work
        return (
            event.kind in {EventKind.COMPACTION, EventKind.TURN_RERUN}
            and self.deps.runtime.phase is not RunPhase.ACCEPTING
        )

    async def _run_turn_rerun(self, event: JournalEvent) -> None:
        """Run a journaled rerun, or settle it if its original reply no longer qualifies."""
        assert self.prepare_rerun_replay is not None
        request = await self.prepare_rerun_replay(event)
        if request is None or isinstance(await self.generate_response(request), Unclaimed):
            await self.deps.settle_ignored_sources((event.event_id,))

    async def _run_job_follow_up(self, event: JournalEvent) -> None:
        """Run the turn a follow-up asks for, then settle a follow-up no reply took."""
        key = follow_up_key(event, self.deps.agent_name)
        # The journal offered the preparing Matrix replay first. Let it take its FIFO place without holding
        # replacement admission. The normal locked due check still decides who reports the jobs.
        await self.lifecycle_coordinator.wait_for_replay_preparation(key.room_id, key.thread_id, self.deps.runtime)
        workflow_control = None
        if event.event_id.startswith(WORKFLOW_CONTROL_FOLLOW_UP_ID_PREFIX):
            workflow_control = event.source.get("workflow_control")
            if not isinstance(workflow_control, str):
                await self.deps.settle_ignored_sources((event.event_id,))
                return
        runtime = get_background_runtime(self.deps.runtime_paths)
        blocker = event.source.get("subagent_update") is True
        if workflow_control is None and runtime is not None:
            active = follow_up_jobs(await runtime.active_blocker_jobs(key))
            ended = follow_up_jobs(await runtime.ended_jobs(key))
            # The child can finish before the queued turn runs; then the normal collect prompt applies.
            blocker = bool(active) and (blocker or not ended)
        request = self._job_follow_up_request(key, event.event_id, blocker=blocker, workflow_control=workflow_control)
        fate = await self._generate_job_follow_up(request)
        if isinstance(fate, Unclaimed):
            await self.deps.settle_ignored_sources((event.event_id,))

    async def _run_compaction(self, event: JournalEvent) -> None:
        origin, requester = event.source.get("origin_event_id"), event.source.get("requester_id")
        if not isinstance(origin, str) or not origin or not isinstance(requester, str) or not requester:
            self.deps.logger.warning("invalid_compaction_source", source=event.event_id)
            await self.deps.settle_ignored_sources((event.event_id,))
            return
        target = MessageTarget.resolve(event.room_id, event.thread_id, origin)
        try:
            fold = partial(self._fold_compaction, target, requester, origin, event.event_id)
            notice = await self.lifecycle_coordinator.run_locked(target, self.deps.runtime, fold)
        except ResponseAdmissionRefusedError:
            raise  # Replacement must replay the pending source.
        except Exception as error:
            if not isinstance(error, ReplyMembershipPendingError | DegradedThreadHistoryError):
                self.deps.logger.exception("manual_compaction_preparation_failed", source=event.event_id)
            notice = _COMPACTION_DEFERRED
        if notice:
            with suppress(Exception):  # Best-effort notice only; transport failure must not retry this row.
                if await self._compaction_epoch(event.room_id, origin, event.event_id) is not None:
                    await self.deps.delivery_gateway.send_text(
                        SendTextRequest(
                            target,
                            notice,
                            provenance=UNRESTRICTED_OUTPUT,
                            skip_mentions=True,
                            extra_content={"msgtype": "m.notice"},
                        ),
                    )
        await self.deps.settle_ignored_sources((event.event_id,))

    async def _compaction_epoch(self, room: str, origin: str, source: str, *, wait: bool = False) -> int | None:
        store = self.deps.replies.store
        try:
            async with asyncio.timeout(3 if wait else None):
                while (owner := await store.admitted_membership_owner(origin)) is None and wait:  # noqa: ASYNC110
                    await asyncio.sleep(0.05)
        except TimeoutError:
            return None
        row_owner = await store.admitted_membership_owner(source)
        epoch = await store.active_membership_epoch(room)
        return epoch if owner == row_owner == (room, epoch) else None

    async def _fold_compaction(self, target: MessageTarget, requester: str, origin: str, source: str) -> str | None:  # noqa: PLR0911
        runtime = self.deps.runtime
        config, paths = runtime.config, self.deps.runtime_paths
        store, room, thread = self.deps.replies.store, target.room_id, target.resolved_thread_id
        if not requester_remains_authorized(
            requester,
            room,
            owner_entity_name=self.deps.agent_name,
            config=config,
            runtime_paths=paths,
            membership_index=runtime.agent_reply_memberships,
        ):
            return None
        scope = self.deps.state_writer.history_scope()
        identity = self.deps.tool_runtime.build_execution_identity(target=target, user_id=requester)
        due = await run_blocking_until_complete(self._read_queued_forced_compaction, target.session_id, scope, identity)
        if not due:
            return None
        if await store.room_history_recovery(room) is not None:
            return _COMPACTION_DEFERRED
        if (epoch := await self._compaction_epoch(room, origin, source, wait=True)) is None:
            return None
        await read_fresh_thread_history(self.deps.resolver, target, strict=True, requester_id=requester)
        budget = TurnBudget(self.deps.runtime.orchestrator.budgets, requester, log_fallback=False)
        plan = resolve_manual_compaction_plan(scope, config, paths, room, thread, budget)
        if isinstance(plan, str):
            return _COMPACTION_DEFERRED
        model_name, inputs = plan
        load = partial(load_scope_session, scope, target.session_id, paths, config, identity)
        context, _ = await load_scrubbed_scope_session(load, partial(self.deps.redacted_history_events, target))
        if context.session is None or not read_scope_state(context.session).force_compact_before_next_run:
            return None
        if await store.room_history_recovery(room) is not None or epoch != await store.active_membership_epoch(room):
            return _COMPACTION_DEFERRED
        build = partial(provider_registry.build_model_provider, config, paths, model_name, execution_identity=identity)
        tool_context = self.deps.tool_runtime.build_turn_context(
            target,
            user_id=requester,
            active_model_name=model_name,
            turn_id=origin,
        )
        lifecycle = MatrixCompactionLifecycle(self.deps.delivery_gateway, target, origin)
        lease_cm = (
            self.active_runs.track(room, thread)
            if self.active_runs is not None and contact_room(config, paths, room, self.deps.agent_name) is None
            else nullcontext()
        )
        async with lease_cm:
            with entity_ai_policy_scope(config, self.deps.agent_name), tool_runtime_context(tool_context):
                empty = await compact_scope_now(context, inputs, build, lifecycle, config, paths)
        return "Nothing to compact." if empty else None

    async def _follow_up_due(self, request: ResponseRequest) -> bool:
        """Decide under the conversation lock whether a follow-up still has jobs to report.

        A reply may have collected them, and the reply to a message of their requester that already waits here reports
        them in its start note, so a non-silent follow-up gives way to that message.
        """
        key = request.follow_up_key
        assert key is not None
        replies = self.deps.replies.store.replies
        if request.workflow_control_follow_up:
            # A user reply can collect ended jobs, but cannot report this independently journaled decision.
            config = self.deps.runtime.config
            if key.recipient not in config.agents or not room_turn_offers(
                config,
                key.recipient,
                "workflow",
                include_code_mode_only=False,
            ):
                return False
            reply = await replies.for_sources((request.response_envelope.source_event_id,))
            return reply is None or not reply.terminal
        waiting = not key.silent and self.lifecycle_coordinator.has_waiting_messages_from(
            request.response_envelope.target,
            key.requester_id,
        )
        runtime = get_background_runtime(self.deps.runtime_paths)
        if not waiting and runtime is not None:
            jobs = follow_up_jobs(await runtime.ended_jobs(key))
            if await unheld_jobs(jobs, replies):
                return True
            if await unheld_jobs(follow_up_jobs(await runtime.active_blocker_jobs(key)), replies):
                return True
        # A follow-up whose own reply a restart cut short answers again, though that reply collected the jobs.
        reply = await replies.for_sources((request.response_envelope.source_event_id,))
        return reply is not None and not reply.terminal

    async def _tighten_follow_up_request(self, request: ResponseRequest) -> ResponseRequest:
        """Persist the follow-up's restrictions before the locked turn can claim its reply."""
        key = request.follow_up_key
        assert key is not None
        envelope = request.response_envelope
        restrictions = envelope.origin.restrictions
        if request.workflow_control_follow_up:
            # A fixed decision needs no tools and must not pause for approval.
            restrictions = TurnRestrictions.combine((restrictions, TurnRestrictions(no_tools=True)))
        elif (runtime := get_background_runtime(self.deps.runtime_paths)) is not None:
            # Even jobs that cannot wake a follow-up may still be collected or send an update to it.
            updates = await runtime.active_parent_update_jobs(key)
            ended = await runtime.ended_jobs(key)
            restrictions = TurnRestrictions.combine((restrictions, follow_up_turn_restrictions((*updates, *ended))))
        restrictions = await self.deps.replies.store.record_follow_up_turn_restrictions(
            envelope.source_event_id,
            restrictions,
        )
        return replace(
            request,
            response_envelope=replace(envelope, origin=replace(envelope.origin, restrictions=restrictions)),
        )

    def _job_follow_up_request(
        self,
        key: ConversationKey,
        follow_up_id: str,
        *,
        blocker: bool = False,
        workflow_control: str | None = None,
    ) -> ResponseRequest:
        """Build the turn that reports a conversation's ended jobs in a new reply; its start note lists the jobs."""
        prompt_name = "BACKGROUND_JOBS_SILENT_FOLLOW_UP_PROMPT" if key.silent else "BACKGROUND_JOBS_FOLLOW_UP_PROMPT"
        if blocker:
            prompt_name = "SUBAGENT_UPDATE_FOLLOW_UP_PROMPT"
        prompt = (
            self.deps.runtime.config.get_prompt(prompt_name)
            if workflow_control is None
            else "[RUNTIME UPDATE, NOT A USER MESSAGE] " + workflow_control + " "
            "Briefly report this decision in the conversation without treating it as a final workflow report. "
            "Do not repeat the control or wait for the workflow. Leave other job results for their own follow-up."
        )
        requester_entity_name = entity_identity_registry(
            self.deps.runtime.config,
            self.deps.runtime_paths,
        ).current_entity_name_for_user_id(key.requester_id)
        envelope = follow_up_envelope(
            key,
            follow_up_id=follow_up_id,
            sender_id=self.deps.matrix_full_id,
            prompt=prompt,
            requester_entity_name=requester_entity_name,
        )
        return ResponseRequest(
            thread_history=(),
            prompt=envelope.body,
            response_envelope=envelope,
            sources=ResponseSources((follow_up_id,), (follow_up_id,)),
            follow_up_key=key,
            user_id=key.requester_id,
            # The follow-up's runs name it as their source, so the replay of one a restart cut short continues them.
            matrix_run_metadata={MATRIX_SOURCE_EVENT_IDS_METADATA_KEY: [follow_up_id]},
        )

    async def _generate_job_follow_up(self, request: ResponseRequest) -> SourceFate:
        """Answer as this agent, or as this team, which owns the jobs its members started."""
        config = self.deps.runtime.config
        team = config.teams.get(self.deps.agent_name)
        if team is None:
            return await self.generate_response(request)
        return await self.generate_team_response_helper(request, member_names=team.agents, team_mode=team.mode)

    def _build_compaction_lifecycle(
        self,
        *,
        target: MessageTarget,
        request: ResponseRequest,
        compactions: ReplyCompactions,
    ) -> ReplyCompactionLifecycle:
        """Record idle compactions on replies, and report foreground compaction only on turns that publish progress."""
        if request.contact is not None or request.participation is not None:
            return ReplyCompactionLifecycle(compactions, None)
        event_id, shows_placeholder = existing_event(request)
        # An automation can redact its placeholder when it has no report.
        reply_to_event_id = event_id if shows_placeholder and not request.unattended else request.reply_to_event_id
        return ReplyCompactionLifecycle(
            compactions,
            MatrixCompactionLifecycle(
                delivery_gateway=self.deps.delivery_gateway,
                target=target,
                reply_to_event_id=reply_to_event_id,
            ),
        )

    async def _has_queued_forced_compaction(
        self,
        session_id: str,
        scope: HistoryScope,
        execution_identity: ToolExecutionIdentity | None,
    ) -> bool:
        """Return whether this scope should compact before creating a reply placeholder.

        Keep the pre-placeholder check cheap: read one session row without its runs, on a thread.
        """
        try:
            return await asyncio.to_thread(
                self._read_queued_forced_compaction,
                session_id=session_id,
                scope=scope,
                execution_identity=execution_identity,
            )
        except Exception as error:
            self.deps.logger.warning(
                "forced_compaction_placeholder_check_failed",
                session_id=session_id,
                scope=scope.key,
                exception_type=error.__class__.__name__,
            )
            return False

    def _read_queued_forced_compaction(
        self,
        session_id: str,
        scope: HistoryScope,
        execution_identity: ToolExecutionIdentity | None,
    ) -> bool:
        storage = self.deps.state_writer.create_storage(execution_identity, scope=scope)
        return has_queued_force_compaction(storage, session_id)

    async def _prepare_request_after_lock(
        self,
        request: ResponseRequest,
        *,
        exclude_history_event_id: str | None = None,
        history_refreshed: bool = False,
    ) -> ResponseRequest:
        """Refresh thread history and rebuild any history-derived payload once locked."""
        try:
            if request.pipeline_timing is not None:
                request.pipeline_timing.mark("thread_refresh_start")
            if not history_refreshed:
                request = await self.locked.refresh_model_history(request, exclude_event_id=exclude_history_event_id)
        except Exception as exc:
            # Leave the selection pending for a fresh read on replay, without losing its acknowledgement.
            _reraise_preparation_error(exc, retry_selection_history=request.selection_thread_id is not None)
        try:
            self.locked.bind_mid_turn_context(request)
            if request.pipeline_timing is not None:
                request.pipeline_timing.mark("thread_refresh_ready")
            system_enrichment_items = with_silent_schedule_delivery(
                request.system_enrichment_items,
                request.response_envelope,
            )
            if request.contact is not None:
                instructions = contact_turn_instructions(
                    self.deps.runtime.config,
                    self.deps.runtime_paths,
                    *request.contact,
                )
                # The runtime owns these instructions; a hook's item under the same key never stands in for them.
                system_enrichment_items = (
                    *(item for item in system_enrichment_items if item.key != instructions.key),
                    instructions,
                )
            request = replace(request, system_enrichment_items=system_enrichment_items)
            if request.selection_thread_id is not None:
                request = await self.deps.request_preparer.prepare_selection(request)
                # A selection's media eligibility is known only after locked preparation.
                self.lifecycle_coordinator.install_mid_turn_gate(
                    request.response_envelope.target,
                    self._mid_turn_gate(request),
                )
                self.locked.bind_mid_turn_context(request)
                return request
            if request.payload_preparation is None:
                return request
            return await self.deps.request_preparer.prepare(request)
        except Exception as exc:
            _reraise_preparation_error(exc)

    def _turn_context(
        self,
        request: ResponseRequest,
        runtime: PreparedResponseRuntime,
        *,
        run_id: str | None,
        requester_id: str | None,
        prompt: str,
        thread_history: Sequence[ResolvedVisibleMessage],
        media: MediaInputs | None,
        transient_enrichment_items: Sequence[EnrichmentItem],
        matrix_message_available: bool,
    ) -> ResponseTurnContext:
        """Build the inputs an agent turn and a team turn share; each adds its own."""
        target = runtime.tool_context.target
        fork_item = thread_fork_item(
            thread_history,
            target.resolved_thread_id,
            self.deps.runtime.config,
            room_id=request.room_id,
            runtime=self.deps.runtime,
        )
        if fork_item is not None:
            transient_enrichment_items = (*transient_enrichment_items, fork_item)
        return ResponseTurnContext(
            entity_label=self.deps.agent_name,
            session_id=runtime.tool_context.target.session_id,
            run_id=run_id,
            correlation_id=correlation_id_for_request(request),
            reply_to_event_id=request.reply_to_event_id,
            room_id=request.room_id,
            thread_id=target.resolved_thread_id,
            requester_id=requester_id,
            matrix_run_metadata=_turn_run_metadata(request),
            recovered_model_calls=request.recovered_model_calls,
            owner_run=request.owner_run,
            current_sender_id=request.response_envelope.origin.speaker_id,
            history_boundary_event_id=request.history_boundary_event_id,
            prompt_source_event_ids=request.prompt_source_event_ids,
            member_display_names=merge_fork_parent_display_names(
                request.member_display_names,
                thread_history=thread_history,
                room_id=request.room_id,
                thread_id=target.resolved_thread_id,
                runtime=self.deps.runtime,
            ),
            transient_enrichment_items=with_matrix_message_target(
                transient_enrichment_items,
                matrix_message_target_item(
                    target,
                    matrix_message_available=matrix_message_available,
                    runtime=self.deps.runtime,
                ),
            ),
            system_enrichment_items=tuple(request.system_enrichment_items),
            # A no-report turn may end empty without retrying or posting an answer.
            allow_no_report_response=request.allows_no_report,
            scheduled_history_budget=request.scheduled_history_budget,
            redacted_history_events=partial(self.deps.redacted_history_events, target),
            prompt=prompt,
            prompt_meta=(
                MessageMeta(runtime_event="wake")
                if request.response_envelope.origin.intent is TurnIntent.JOB_FOLLOW_UP
                and not request.follow_up_prompt_folded
                else EMPTY_META
            ),
            current_timestamp_ms=request.current_timestamp_ms,
            current_prompt_is_structured=request.current_prompt_is_structured,
            thread_history=thread_history,
            media=media,
            show_tool_calls=runtime.show_tool_calls,
            show_reasoning=show_reasoning(self.deps.runtime.config, self.deps.agent_name),
            execution_identity=runtime.tool_context.execution_identity,
            pipeline_timing=request.pipeline_timing,
        )

    async def _with_room_activity(self, ctx: ResponseTurnContext) -> ResponseTurnContext:
        """Attach the room activity notice once the turn's mode and tool access are known."""
        message = await room_activity_context_message(
            ctx,
            runtime=self.deps.runtime,
            runtime_paths=self.deps.runtime_paths,
            reader=self.deps.resolver.deps.conversation_reader,
            agent_user_id=self.deps.matrix_full_id,
        )
        return (
            ctx if message is None else replace(ctx, runtime_context_messages=(*ctx.runtime_context_messages, message))
        )

    def _agent_turn_context(
        self,
        request: ResponseRequest,
        *,
        runtime: PreparedResponseRuntime,
        run_id: str | None,
        active_event_ids: set[str],
        knowledge: AgentKnowledge | None,
        transient_enrichment_items: Sequence[EnrichmentItem],
        compaction_lifecycle: CompactionLifecycle | None,
    ) -> ResponseTurnContext:
        """Build every input of one agent response turn.

        A contact turn offers only its contact's tools, none that would show an approval card to the other side, and
        no interactive questions, since its reply never shows. Its calls run inline, because a background job is
        published in its room's state, which the other side reads.
        """
        tool_names = (
            None
            if request.contact is None
            else contact_turn_tools(
                self.deps.runtime.config,
                self.deps.runtime_paths,
                self.deps.agent_name,
                *request.contact,
            )
        )
        state_root = resolve_agent_storage(
            self.deps.agent_name,
            self.deps.runtime.config,
            self.deps.runtime_paths,
            runtime.tool_context.execution_identity,
        ).state_root
        shared = self._turn_context(
            request,
            runtime,
            run_id=run_id,
            requester_id=request.user_id,
            prompt=request.prompt,
            thread_history=request.thread_history,
            media=runtime.media_inputs,
            transient_enrichment_items=transient_enrichment_items,
            matrix_message_available=room_turn_offers(self.deps.runtime.config, self.deps.agent_name, "matrix_message"),
        )
        return replace(
            shared,
            agent_mode=runtime.planned_agent_mode
            or resolve_agent_mode(
                self.deps.runtime_paths,
                state_root,
                self.deps.agent_name,
                runtime.tool_context.target.session_id,
            ),
            active_model_name=runtime.active_model_name,
            active_event_ids=frozenset(active_event_ids),
            participation=runtime.participation,
            model_prompt=runtime.model_prompt,
            compaction_lifecycle=compaction_lifecycle,
            refresh_scheduler=self.locked.knowledge_refresh_scheduler(),
            knowledge=knowledge,
            include_interactive_questions=request.contact is None,
            supports_native_tool_approval=request.contact is None,
            goal_start_invocation=request.owner_run_invocation
            if not request.response_envelope.origin.restrictions.no_tools
            and not request.response_envelope.origin.restrictions.denies_all
            and not request.goal_open
            and can_offer_goal_start(
                self.deps.runtime.config,
                self.deps.runtime_paths,
                owner_run=shared.owner_run,
                delegation_depth=shared.delegation_depth,
                supports_native_tool_approval=request.contact is None,
                execution_identity=shared.execution_identity,
                origin=request.response_envelope.origin,
                requester_id=shared.requester_id,
            )
            else None,
            inline_tools=request.contact is not None,
            tool_names=tool_names,
        )

    async def _admit_locked_turn(
        self,
        request: ResponseRequest,
        *,
        history_scope: HistoryScope,
        reply_entity_names: tuple[str, ...] = (),
    ) -> ResponseRequest | SourceFate:
        """Pass locked authorization and terminal-source gates, then claim the reply, before setup."""
        if not await self.locked.request_remains_authorized(request, reply_entity_names=reply_entity_names):
            return Unclaimed(UnclaimedReason.REVOKED)
        if request.on_lifecycle_lock_acquired is not None:
            request.on_lifecycle_lock_acquired()
        prepared = await self._prepare_locked_source(request)
        if not isinstance(prepared, ResponseRequest):
            assert not isinstance(prepared, _TerminalClaimedSource)
            return prepared
        claimed = await self._claim_reply_span(prepared, history_scope=history_scope)
        if not isinstance(claimed, ResponseRequest):
            return claimed
        if claimed.on_reply_claimed is not None:
            await claimed.on_reply_claimed()
        await record_silent_schedule_started_if_needed(
            entity_name=self.deps.agent_name,
            agent_names=claimed.participating_agent_names or (self.deps.agent_name,),
            envelope=claimed.response_envelope,
            config=self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
        )
        return claimed

    async def _with_interrupted_attempt(
        self,
        request: ResponseRequest,
        *,
        session_id: str,
        history_scope: HistoryScope | None,
        execution_identity: ToolExecutionIdentity | None,
    ) -> ResponseRequest:
        """Tell a replayed turn, or a retried regeneration, what its stopped attempts showed and ran.

        A restart, whether a crash, an orderly shutdown, an entity replacement
        or an approved run cut short, leaves the reply streaming and its sources
        pending, so replay claims that reply. Its records say what the stopped
        attempt may have shown, which stays in the message with the new attempt's
        answer below it, and every tool call it made, shown or not. The same
        account goes into the new attempt's prompt, where later turns keep it.

        An attempt that takes over one a restart cut short, a replay or the retry of an
        edit's regeneration, first recovers the runs those attempts stored in ``history_scope``,
        so its request continues from their own messages; a regeneration nothing cut short
        starts fresh. The account lists the recorded calls either way: a recovered run is
        history like any run, which the agent's limits, the request's budget or a compaction
        may leave out. A turn restarts cut short more than ``_NATIVE_RECOVERY_LIMIT`` times
        recovers none and drops those it recovered before, in case continuing from them is
        what stops it; an approval pause is no restart.
        """
        handle = current_span()
        if handle is None or handle.span.kind not in {rl.SpanKind.REPLAY, rl.SpanKind.REGENERATION}:
            return request
        recorded = await handle.runtime.interrupted_tool_calls(handle)
        restarts = await handle.runtime.restart_interruptions(handle)
        if restarts and history_scope is not None:
            turn = await self.deps.state_writer.recover_interrupted_turn(
                execution_identity=execution_identity,
                scope=history_scope,
                session_id=session_id,
                event_ids={*request.sources.pending_event_ids, *request.sources.logical_source_event_ids},
                natively=restarts <= _NATIVE_RECOVERY_LIMIT,
                owner_run_invocation=request.owner_run_invocation,
            )
            if turn.owner_run is not None:
                request = replace(request, recovered_owner_run=turn.owner_run)
            if turn.prompt_folded and request.response_envelope.origin.intent is TurnIntent.JOB_FOLLOW_UP:
                prompt = (
                    "[SYSTEM NOTICE - INTERRUPTED TURN RESUMED] Continue from the compacted history "
                    "and interrupted attempt record below."
                )
                request = replace(request, prompt=prompt, model_prompt=prompt, follow_up_prompt_folded=True)
            if turn.attempts:
                runtime = get_background_runtime(self.deps.runtime_paths)
                journal = self.deps.runtime.orchestrator.event_journal_store
                # An instance that runs no jobs, or has yet to recover them, still tells whose each saved one is.
                load_jobs = (
                    runtime.receipt_jobs if runtime is not None else lambda ids: saved_jobs(journal(), receipt_ids=ids)
                )
                # The turn's runs name the recovered runs they continue, which its answer links and whose cost it reports.
                received = (await carried_job_cost(turn.ran, load_jobs)).to_metadata()
                carried = with_prior_usage({CONTINUED_RUNS_METADATA_KEY: turn.attempts, **received}, turn.usage) or {}
                request = replace(
                    request,
                    matrix_run_metadata={**(request.matrix_run_metadata or {}), **carried},
                    recovered_model_calls=turn.model_calls,
                )
        return self._with_recorded_interrupted_attempt(request, handle, recorded)

    def _with_recorded_interrupted_attempt(
        self,
        request: ResponseRequest,
        handle: SpanHandle,
        recorded: tuple[ToolTraceEntry, ...],
    ) -> ResponseRequest:
        """Tell a new attempt what its stopped attempts showed and which tool calls they made, from the reply's records."""
        stopped_work = handle.stopped_work()
        model_prompt = interrupted_attempt_model_prompt(
            request.model_prompt if request.model_prompt is not None else request.prompt,
            span_kind=handle.span.kind,
            stopped_work=stopped_work,
            recorded=recorded,
        )
        if model_prompt is None:
            return request
        self.deps.logger.info(
            "interrupted_attempt_resumed",
            response_event_id=existing_event_id(request),
            attempt_shown=bool(stopped_work),
            recorded_tool_calls=len(recorded),
        )
        return replace(request, model_prompt=model_prompt)

    async def _prepare_locked_source(
        self,
        request: ResponseRequest,
    ) -> ResponseRequest | SourceFate | _TerminalClaimedSource:
        """Apply the owner gate to this exact request history, before and after refresh.

        A source deleted or answered elsewhere while the request waited ends it.
        A claimed span ends through its records, which settle its sources. Before
        the claim, a reply an earlier attempt left ends through its records too,
        though they do not settle this request's own pending sources (an edit's
        revision), so its caller still settles those. When others survive and no
        reply exists yet, only the terminal ones settle and the rest answer as
        their own turn.
        """
        preparation = (
            await run_coroutine_until_complete(request.prepare_source_turn(request.thread_history))
            if request.prepare_source_turn is not None
            else None
        )
        if preparation is None or not preparation.invalid:
            return request
        handle = current_span()
        self.deps.logger.info(
            "response_suppressed_for_terminal_source",
            source_event_id=request.response_envelope.source_event_id,
            surviving_source_count=len(preparation.surviving),
        )
        source_deleted = await self._sources_deleted(request)
        if handle is not None and not handle.exited:
            return _TerminalClaimedSource(source_deleted=source_deleted)
        if await self.deps.delivery_gateway.settle_unclaimed_reply(
            (*request.sources.pending_event_ids, *request.sources.logical_source_event_ids),
            source_deleted=source_deleted,
        ):
            # A reply exists: its sources stay together and the whole request ends.
            return Unclaimed(UnclaimedReason.TERMINAL_SOURCES)
        return Unclaimed(UnclaimedReason.TERMINAL_SOURCES, preparation)

    async def _sources_deleted(self, request: ResponseRequest) -> bool:
        """Return whether deletion made the request's sources terminal: all of them, or the edit driving it.

        A source answering for a relayed message is deleted with that message.
        """
        driving = request.response_envelope.source_event_id
        logical = request.sources.logical_source_event_ids
        deleted = await self.deps.replies.store.deleted_event_ids(request.room_id, (driving, *logical))
        return deleted.issuperset(logical) or (driving not in logical and driving in deleted)

    async def _send_placeholder(
        self,
        request: ResponseRequest,
        *,
        history_scope: HistoryScope,
        execution_identity: ToolExecutionIdentity,
        placeholder_message: str | None,
    ) -> str | None:
        """Create the eager placeholder; automations keep it so they can be stopped during compaction."""
        target = request.response_envelope.target
        if (
            placeholder_message is None
            or existing_event_id(request) is not None
            or (
                not request.unattended
                and await self._has_queued_forced_compaction(target.session_id, history_scope, execution_identity)
            )
        ):
            return None
        handle = current_span()
        assert handle is not None, "a placeholder is its reply's create"
        extra_content: dict[str, Any] = {
            STREAM_STATUS_KEY: STREAM_STATUS_PENDING,
            **collapsed_reply_content(request.response_envelope.origin.silent),
        }
        if request.unattended and "msgtype" not in extra_content:
            extra_content["msgtype"] = "m.notice"
        if handle.reply_model is not None:
            extra_content.update(streaming_ai_run_content(handle.reply_model))
        try:
            placeholder_event_id = await self.deps.delivery_gateway.send_text(
                SendTextRequest(
                    provenance=TurnOutput(handle.base.turn_restrictions),
                    target=target,
                    response_text=placeholder_message,
                    extra_content=extra_content,
                    # A streamed answer creates its visible message here and
                    # only edits it afterwards, so this send is the one a crash
                    # could duplicate into two answers in the room.
                    reply_write=initial_write(
                        handle,
                        Presentation(
                            placeholder=placeholder_message,
                            show_tool_calls=handle.base.show_tool_calls,
                            turn_restrictions=handle.base.turn_restrictions,
                        ),
                        placeholder_only=True,
                    ),
                ),
            )
        except ReplyWriteRefusedError:
            # The reply's rule wrote no create, as after a Stop or once the reply's event is already bound; the rule
            # decided the reply, and the turn goes on without a placeholder.
            return None
        if placeholder_event_id is not None and request.pipeline_timing is not None:
            request.pipeline_timing.mark("placeholder_sent")
            request.pipeline_timing.mark_first_visible_reply("placeholder")
        return placeholder_event_id

    async def _prepare_claimed_request(
        self,
        request: ResponseRequest,
        *,
        placeholder_event_id: str | None,
        history_scope: HistoryScope | None = None,
        execution_identity: ToolExecutionIdentity | None = None,
        history_refreshed: bool = False,
    ) -> ResponseRequest | SourceFate | _TerminalClaimedSource:
        """Refresh a claimed turn's history and payload, gate its sources again, and tell it what an earlier attempt did.

        ``history_scope`` is the scope the turn's runs store in, as ``execution_identity``; a turn that runs nothing
        names none.
        """
        # The turn answers in the target that owns its lock, whatever envelope its payload preparation returns.
        target = request.response_envelope.target
        request = await self._prepare_request_after_lock(
            request,
            exclude_history_event_id=placeholder_event_id,
            history_refreshed=history_refreshed,
        )
        if request.response_envelope.target != target:
            request = replace(request, response_envelope=replace(request.response_envelope, target=target))
        prepared = await self._prepare_locked_source(request)
        if not isinstance(prepared, ResponseRequest):
            return prepared
        return await self._with_interrupted_attempt(
            prepared,
            session_id=target.session_id,
            history_scope=history_scope,
            execution_identity=execution_identity,
        )

    async def _finalize_unanswered(
        self,
        request: ResponseRequest,
        outcome: FinalDeliveryOutcome,
        *,
        response_kind: str,
        post_response_outcome: ResponseOutcome | None = None,
    ) -> None:
        """Finalize one locked turn that ended without running its response lifecycle."""
        final_post_outcome = post_response_outcome or ResponseOutcome()
        await self.locked.build_lifecycle(request, response_kind=response_kind).finalize(
            outcome,
            build_post_response_outcome=lambda _final_outcome: final_post_outcome,
            post_response_deps=lambda: self.locked.post_response_deps(request),
        )

    async def _run_cancellable_preparation[T](
        self,
        request: ResponseRequest,
        *,
        response_kind: str,
        coroutine: Coroutine[Any, Any, T | _TerminalClaimedSource | Suppressed],
    ) -> T | Owned:
        """Run post-placeholder turn preparation inside a span-registered task; settle cleanly on span cancel."""
        result = await self.locked.run_stoppable(request, coroutine, delivery_started=False)
        if isinstance(result, _TerminalClaimedSource):
            handle = current_span()
            if handle is not None and not handle.exited:
                await self.deps.delivery_gateway.end_reply_span(
                    handle,
                    terminal_source_decision(source_deleted=result.source_deleted),
                )
            return Owned()
        if isinstance(result, Suppressed):
            await self._end_unanswered(
                request,
                FinalDeliveryOutcome(ending=result),
                response_kind=response_kind,
                post_response_outcome=ResponseOutcome(),
            )
            return Owned()
        if isinstance(result, FinalDeliveryOutcome):
            await self._finalize_unanswered(request, result, response_kind=response_kind)
            return Owned()
        return result

    async def _begin_locked_turn(
        self,
        request: ResponseRequest,
        *,
        history_scope: HistoryScope,
        reply_entity_names: tuple[str, ...] = (),
        response_kind: str = "ai",
    ) -> ResponseRequest | SourceFate:
        """Admit and prepare one turn that shows no placeholder, after its lifecycle lock is acquired."""
        admitted = await self._admit_locked_turn(
            request,
            history_scope=history_scope,
            reply_entity_names=reply_entity_names,
        )
        if not isinstance(admitted, ResponseRequest):
            return admitted
        return await self._run_cancellable_preparation(
            admitted,
            response_kind=response_kind,
            coroutine=self._prepare_claimed_request(admitted, placeholder_event_id=None),
        )

    async def _finalize_without_running_locked(
        self,
        request: ResponseRequest,
        *,
        response_kind: str,
        history_scope: HistoryScope | None = None,
        reply_entity_names: tuple[str, ...] = (),
        suppression: Suppression = Suppression.EMPTY_PROMPT,
    ) -> SourceFate:
        """Finalize a turn that runs nothing through the canonical response lifecycle: its claimed reply shows nothing.

        That is an empty prompt, or a turn in a removed contact's room.
        """
        prepared = await self._begin_locked_turn(
            request,
            history_scope=history_scope or self.deps.state_writer.history_scope(),
            reply_entity_names=reply_entity_names,
            response_kind=response_kind,
        )
        if not isinstance(prepared, ResponseRequest):
            return prepared
        await self._end_unanswered(
            prepared,
            FinalDeliveryOutcome(ending=Suppressed(suppression)),
            response_kind=response_kind,
            post_response_outcome=ResponseOutcome(),
        )
        return Owned()

    async def _end_unanswered(
        self,
        request: ResponseRequest,
        outcome: FinalDeliveryOutcome,
        *,
        response_kind: str,
        post_response_outcome: ResponseOutcome,
    ) -> bool:
        """End a locked turn that answers nothing; return whether it had claimed a reply.

        A claimed reply ends showing nothing, its placeholder gone as a suppressed answer's is.
        """
        handle = current_span()
        if handle is None or handle.exited:
            claimed = False
        else:
            claimed = True
            await self.deps.delivery_gateway.end_reply_span(handle, suppress_decision(handle))
        await self._finalize_unanswered(
            request,
            outcome,
            response_kind=response_kind,
            post_response_outcome=post_response_outcome,
        )
        return claimed

    async def generate_team_response_helper(
        self,
        request: ResponseRequest,
        *,
        member_names: Sequence[str],
        team_mode: str,
    ) -> SourceFate:
        """Generate a team response of ``member_names`` with lifecycle locking and queued-message state."""
        return await self._run_team_turn(
            request,
            _TeamResponseRequest(member_names=tuple(member_names), team_mode=team_mode),
        )

    async def deliver_fixed_reply(self, request: ResponseRequest, reply: FixedReply) -> SourceFate:
        """Answer through the owning span, editing its existing reply if this is a regeneration."""
        request = self.locked.with_contact(request)
        response_kind = "team" if self.deps.agent_name in self.deps.runtime.config.teams else "ai"
        return await self._run_locked_response_lifecycle(
            request,
            response_kind=response_kind,
            locked_operation=lambda: self._run_locked_turn(request, team=None, fixed_reply=reply),
            signal_queued_message=False,
            install_mid_turn_judge=False,
        )

    async def _run_team_turn(self, request: ResponseRequest, team_request: _TeamResponseRequest) -> SourceFate:
        return await self._run_locked_response_lifecycle(
            request,
            response_kind="team",
            locked_operation=lambda: self._run_locked_turn(request, team=team_request),
            member_names=team_request.member_names,
        )

    async def generate_response_for_empty_prompt(
        self,
        request: ResponseRequest,
        *,
        response_kind: str,
    ) -> SourceFate:
        """Finalize an empty prompt through the locked lifecycle before setup side effects."""
        request = self.locked.with_contact(request)
        return await self._run_locked_response_lifecycle(
            request,
            response_kind=response_kind,
            locked_operation=lambda: self._finalize_without_running_locked(request, response_kind=response_kind),
        )

    @asynccontextmanager
    async def _track_turn_active_run(
        self,
        request: ResponseRequest,
    ) -> AsyncIterator[Callable[[ParticipationGate | None], None]]:
        """Bind one turn-level active-run lease that activates idempotently once visible progress starts."""
        if self.active_runs is None or request.contact is not None:
            yield _noop_activate_run
            return
        async with (
            self.active_runs.track(request.room_id, request.thread_id, active=False) as lease,
            self.active_runs.deferred_activation(lease) as activate_lease,
        ):
            approval_watcher: asyncio.Task[None] | None = None

            def activate_if_visible(participation: ParticipationGate | None) -> None:
                nonlocal approval_watcher
                if participation is None or participation.approved:
                    activate_lease()
                    return
                if approval_watcher is None:

                    async def watch_approval() -> None:
                        if await participation.wait_for_approval():
                            activate_lease()

                    approval_watcher = asyncio.create_task(watch_approval())

            try:
                yield activate_if_visible
            finally:
                if approval_watcher is not None:
                    approval_watcher.cancel()
                    with suppress(asyncio.CancelledError):
                        await approval_watcher

    async def _run_locked_turn(
        self,
        request: ResponseRequest,
        *,
        team: _TeamResponseRequest | None,
        participation: ParticipationGate | None = None,
        fixed_reply: FixedReply | None = None,
    ) -> SourceFate:
        """Admit, prepare, generate, and settle one agent or team turn while the conversation's lock is held.

        ``team`` names the members a team turn runs; an agent turn has none, and only it may wait on a participation
        decision. A preparation failure before that decision ends the turn quietly, as a failed check. What differs
        between the two kinds is decided in ``_prepare_agent_turn`` and ``_prepare_team_turn``.
        """
        async with self._track_turn_active_run(request) as activate_run:
            try:
                prepared = await self._prepare_locked_turn(
                    request,
                    team=team,
                    participation=participation,
                    activate_run=activate_run,
                    fixed_reply=fixed_reply,
                )
            except (ReplyMembershipPendingError, RevisionSnapshotChangedError, ResponseAdmissionRefusedError):
                raise
            except Exception as error:
                if (
                    participation is None
                    or participation.decision is not None
                    or any(notice.stopped_reply for notice in request.notices)
                ):
                    raise
                participation.decline("preparation_failed")
                return await self._end_unprepared_turn(request, error, participation)
            if isinstance(prepared, _AuthoredFixed):
                self._set_span_reply_model(None)
                await self._settle_fixed_reply(
                    prepared.request,
                    prepared.reply,
                    response_kind="ai",
                    authored_turn=prepared.turn,
                )
                return Owned()
            if not isinstance(prepared, _LockedTurn):
                return prepared
            await self._generate_and_settle(prepared)
            return Owned()

    def _runs_nothing(self, request: ResponseRequest) -> Suppression | None:
        """Return why a locked turn ends unanswered without running: an empty prompt, or a contact no longer active.

        A contact turn read its contact before it waited for the conversation, so it reads the store again once it holds
        it: a removed contact's room takes no more turns, even one admitted or queued before the removal.
        """
        if not request.prompt.strip():
            return Suppression.EMPTY_PROMPT
        if request.contact is None:
            return None
        current = contact_room(self.deps.runtime.config, self.deps.runtime_paths, request.room_id, self.deps.agent_name)
        return None if current is not None and current[0].status == "active" else Suppression.CONTACT_TURN

    async def _send_contact_receipt(self, request: ResponseRequest) -> None:
        """Put 👀 on the message a contact turn answers, the only progress it shows.

        The fixed emoji carries nothing the model wrote, so it skips the contact's message policy, but like every send
        it reads the contact again: a contact removed while the turn prepared or waited on its participation gets none.
        Like typing, it is best-effort, so failing to send it never fails the turn.
        """
        try:
            if self._runs_nothing(request) is not None:
                return
            with allowed_send():
                await self.deps.delivery_gateway.send_judgment_reaction(
                    turn_id=request.response_envelope.source_event_id,
                    room_id=request.room_id,
                    event_id=request.sources.logical_source_event_ids[-1],
                    key="👀",
                    kind="contact_turn",
                )
        except Exception:
            self.deps.logger.warning("contact_turn_receipt_failed", room_id=request.room_id, exc_info=True)

    async def _prepare_locked_turn(  # noqa: C901, PLR0915 - ordered gates shared by fixed, agent, and team turns
        self,
        request: ResponseRequest,
        *,
        team: _TeamResponseRequest | None,
        participation: ParticipationGate | None,
        activate_run: Callable[[ParticipationGate | None], None] = _noop_activate_run,
        fixed_reply: FixedReply | None = None,
    ) -> _LockedTurn | _AuthoredFixed | SourceFate:
        """Admit and prepare one turn: what its generation and settlement read, or what became of its sources.

        With a placeholder or a direct visible automation, a terminal preparation failure is a dispatch failure the
        reply records show and settle; otherwise a failure can release the reply for a retry.
        """
        target = request.response_envelope.target
        execution_identity = self.deps.tool_runtime.build_execution_identity(target=target, user_id=request.user_id)
        response_kind = "team" if team is not None or self.deps.state_writer.history_scope().kind == "team" else "ai"
        member_names = () if team is None else team.member_names
        request = replace(request, participating_agent_names=member_names or (self.deps.agent_name,))
        history_scope = (
            self.deps.state_writer.history_scope()
            if team is None
            else self.deps.state_writer.team_history_scope(
                member_names,
                requester_user_id=execution_identity.requester_id,
            )
        )
        if (suppression := self._runs_nothing(request)) is not None:
            return await self._finalize_without_running_locked(
                request,
                response_kind=response_kind,
                history_scope=history_scope,
                reply_entity_names=member_names,
                suppression=suppression,
            )
        admitted = await self._admit_locked_turn(
            request,
            history_scope=history_scope,
            reply_entity_names=member_names,
        )
        if not isinstance(admitted, ResponseRequest):
            return admitted
        request = admitted
        route_refreshed = request.can_refresh_route
        if route_refreshed:
            refreshed = await self._run_cancellable_preparation(
                request,
                response_kind=response_kind,
                coroutine=self._refresh_claimed_route(request),
            )
            if not isinstance(refreshed, ResponseRequest):
                return refreshed
            request = refreshed
        handle = current_span()
        reply = fixed_reply or (request.disposition.fixed_reply if request.disposition is not None else None)
        if reply is None and handle is not None and request.disposition is SourceDisposition.GOAL:
            handle.base = replace(handle.base, mention_names=request.mention_names)
            reply = await goal_start_refusal(
                self.deps.replies.store.goals,
                request,
                reply_id=handle.reply_id,
                ad_hoc_team=team is not None and self.deps.agent_name not in self.deps.runtime.config.teams,
            )
        if reply is not None:
            activate_run(None)
            await self._settle_fixed_reply(request, reply, response_kind=response_kind)
            return Owned()
        if route_refreshed:
            self.lifecycle_coordinator.install_mid_turn_gate(target, self._mid_turn_gate(request))
        team = await self._select_model_path(request, team)
        request, participation = await _normalize_late_stopped_reply(request, participation)
        model_scope = self._model_scope(target, explicit=request.scheduled_model)
        runtime_model: TurnModel | None = None
        team_models: TeamTurnModelSelection | None = None
        if team is None:
            _approve_continued_reply(participation, request)
            # The cold-cache judge sees the model before the budget, which the response runtime applies after it.
            runtime_model = resolve_turn_model(
                self.deps.runtime.config,
                self.deps.runtime_paths,
                model_scope,
                None,
            )
            placeholder_model_name: str | None = self._agent_placeholder_model_name(
                target,
                requester_id=request.response_envelope.requester_id,
                explicit=runtime_model.model_name,
            )
        else:
            team_models = resolve_team_turn_models(
                self.deps.runtime.config,
                self.deps.runtime_paths,
                model_scope,
                list(team.member_names),
                self._turn_budget(request),
            )
            placeholder_model_name = team_models.team_model_name
        # A planner (or resumed workflow) may answer without a model.
        replay = handle is not None and handle.span.kind is rl.SpanKind.REPLAY
        has_planner = has_turn_planners(self.deps.tool_runtime)
        authored_registry = authored_offer_registry(self.locked, request) if team is None else None
        self._set_span_reply_model(
            placeholder_model_name
            if team is not None
            or (authored_registry is None and (request.requires_model_loop or not (has_planner or replay)))
            else None,
        )
        activate_run(participation)
        may_show_placeholder = request.contact is None and request.participation is None
        new_placeholder_event_id = await self._send_placeholder(
            request,
            history_scope=history_scope,
            execution_identity=execution_identity,
            placeholder_message=(
                None if not may_show_placeholder else AGENT_PLACEHOLDER if team is None else TEAM_PLACEHOLDER
            ),
        )
        self.locked.start_stop_button(request, new_placeholder_event_id or existing_event_id(request))

        async def prepare_turn() -> _LockedTurn | _AuthoredFixed | SourceFate | _TerminalClaimedSource | Suppressed:
            try:
                prepared = await self._prepare_claimed_request(
                    request,
                    placeholder_event_id=new_placeholder_event_id,
                    history_scope=history_scope,
                    execution_identity=execution_identity,
                    history_refreshed=route_refreshed and not request.requires_model_history_refresh,
                )
                if not isinstance(prepared, ResponseRequest):
                    return prepared
                if handle is not None:
                    prepared, notice = await admit_goal(
                        self.deps.replies.store.goals,
                        prepared,
                        entity=self.deps.agent_name,
                        kind="team" if response_kind == "team" else "agent",
                        reply_id=handle.reply_id,
                        max_wakes=self.deps.runtime.config.defaults.max_automatic_wakes,
                    )
                    if notice is not None:
                        await self._settle_fixed_reply(prepared, notice, response_kind=response_kind)
                        return Owned()
                prepared = await self.deps.request_preparer.with_system_enrichment(
                    prepared,
                    target_member_names=member_names or None,
                )
                if team is None:
                    assert runtime_model is not None
                    return await self._prepare_agent_turn(
                        prepared,
                        source_request=request,
                        authored_registry=authored_registry,
                        runtime_model=runtime_model,
                        history_scope=history_scope,
                        execution_identity=execution_identity,
                        participation=participation,
                    )
                assert team_models is not None
                return await self._prepare_team_turn(
                    prepared,
                    team=team,
                    team_models=team_models,
                    history_scope=history_scope,
                )
            except Exception as error:
                _reraise_preparation_error(
                    error,
                    retry_selection_history=request.selection_thread_id is not None,
                    show_on_reply=new_placeholder_event_id is not None
                    or (request.unattended and may_show_placeholder)
                    or (
                        handle is not None
                        and request.interactive_span_id == handle.span_id
                        and handle.reply.event_id is not None
                        and handle.reply.confirmed
                        and handle.reply.placeholder_only
                    ),
                )

        return await self._run_cancellable_preparation(
            request,
            response_kind=response_kind,
            coroutine=prepare_turn(),
        )

    async def _refresh_claimed_route(
        self,
        request: ResponseRequest,
    ) -> ResponseRequest | SourceFate | _TerminalClaimedSource:
        # Routed sources are local. Check their revision and disposition before committing to a placeholder,
        # then authorize any deferred fork parent independently if the reply needs model preparation.
        request = await self.locked.refresh_model_history(request, include_cross_room_forks=False)
        request = await self.deps.request_preparer.refresh_route(request)
        return await self._prepare_locked_source(request)

    async def _select_model_path(
        self,
        request: ResponseRequest,
        team: _TeamResponseRequest | None,
    ) -> _TeamResponseRequest | None:
        preparation = request.payload_preparation
        if preparation is not None and preparation.on_model_response_selected is not None:
            await preparation.on_model_response_selected()
        if team is not None:
            _queue_ordinary_prompt_title(request)
        if team is not None and preparation is not None and preparation.select_team_mode and request.prompt:
            fallback_mode = TeamMode.COLLABORATE if preparation.dispatch.routed_team else TeamMode(team.team_mode)
            with live_config_context(lambda: self.deps.runtime.config):
                mode = await select_ad_hoc_team_mode(
                    request.prompt,
                    team.member_names,
                    self.deps.runtime.config,
                    self.deps.runtime_paths,
                    fallback_mode=fallback_mode,
                )
            return replace(team, team_mode=mode.value)
        return team

    async def _settle_fixed_reply(
        self,
        request: ResponseRequest,
        reply: FixedReply,
        *,
        response_kind: str,
        authored_turn: AuthoredTurn | None = None,
    ) -> None:
        """Settle a claimed turn with one final delivery and no model execution."""
        target = request.response_envelope.target
        lifecycle = self.locked.build_lifecycle(request, response_kind=response_kind, authored_turn=authored_turn)
        progress = TurnProgress()

        async def deliver_fixed(message_id: str | None) -> FinalDeliveryOutcome:
            if authored_turn is not None:
                handle = current_span()
                _raise_if_stopped(handle)
                authorized = await authored_turn._check()
                _raise_if_stopped(handle)
                if not authorized:
                    return FinalDeliveryOutcome(ending=Suppressed(Suppression.HOOK))
            delivery = await self.deps.delivery_gateway.deliver_final(
                FinalDeliveryRequest(
                    target=target,
                    existing_event_id=message_id,
                    response_text=reply.text,
                    identity=lifecycle.identity,
                    tool_trace=None,
                    extra_content=None,
                    run_succeeded=True,
                    authored_reply_authority=None if authored_turn is None else authored_turn._authority,
                ),
            )
            self._note_final_delivery_timing(request, delivery)
            return delivery

        await self.locked.run_and_settle_locked_response(
            request,
            lifecycle=lifecycle,
            progress=progress,
            response_function=deliver_fixed,
            build_post_response_outcome=lambda _final_outcome: ResponseOutcome(),
            post_response_deps=lambda: self.locked.post_response_deps(request),
        )

    async def _prepare_team_turn(
        self,
        request: ResponseRequest,
        *,
        team: _TeamResponseRequest,
        team_models: TeamTurnModelSelection,
        history_scope: HistoryScope,
    ) -> _LockedTurn:
        """Prepare an admitted team turn: its members' context, its leader's dispatch, and the stream that runs it."""
        target = request.response_envelope.target
        agent_names = list(team.member_names)
        memory_prompt, memory_thread_history, prepared_prompt, model_thread_history = prepare_memory_and_model_context(
            request.prompt,
            request.thread_history,
            config=self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
            # A team turn is dated in the zone of the entity whose bot runs it, as its leader and prompt are.
            timezone=entity_timezone(self.deps.runtime.config, self.deps.agent_name),
            model_prompt=request.model_prompt,
        )
        tool_context = self.deps.tool_runtime.build_turn_context(
            target,
            user_id=request.user_id or "",
            active_model_name=team_models.team_model_name,
            attachment_ids=request.attachment_ids,
            fork_parent_scopes=_request_fork_parent_scopes(request, target),
            correlation_id=correlation_id_for_request(request),
            source_envelope=request.response_envelope,
            turn_id=request.turn_id,
        )
        execution_identity = tool_context.execution_identity
        configured_team_name = self.deps.runtime.config.configured_team_name(self.deps.agent_name)
        self.deps.runtime.config.assert_team_agents_supported(
            agent_names,
            allow_direct_private_agents=allow_direct_private_team_agents(
                execution_identity,
                configured_team_name=configured_team_name,
            ),
        )
        orchestrator = self.deps.runtime.orchestrator
        show_tool_calls = self._turn_show_tool_calls()
        runtime = PreparedResponseRuntime(
            media_inputs=request.media or MediaInputs(),
            model_prompt=prepared_prompt,
            active_model_name=team_models.team_model_name,
            budget_fallback_from=team_models.budget_fallback_from,
            show_tool_calls=show_tool_calls,
            tool_context=self._reply_tool_context(tool_context, request, show_tool_calls=show_tool_calls),
        )
        self._set_span_reply_model(runtime.active_model_name)
        run_id = str(uuid4())
        mode = TeamMode(team.team_mode)
        team_spec = TeamTurnSpec(
            agent_names=agent_names,
            mode=mode,
            orchestrator=orchestrator,
            model_name=team_models.team_model_name,
            member_model_names=team_models.member_model_names,
            configured_team_name=configured_team_name,
            response_sender_id=self.deps.matrix_full_id,
            allow_standalone_no_report=request.silent_schedule is not None,
        )
        # Team entries refine entity_label to the materialized team label and
        # append the knowledge-availability enrichment before the turn runs.
        team_turn_ctx = self._turn_context(
            request,
            runtime,
            run_id=run_id,
            # A team turn without a requester answers for the identity it runs as.
            requester_id=request.user_id or execution_identity.requester_id,
            prompt=prepared_prompt,
            thread_history=model_thread_history,
            media=request.media,
            transient_enrichment_items=request.transient_enrichment_items,
            matrix_message_available=any(
                room_turn_offers(self.deps.runtime.config, name, "matrix_message") for name in agent_names
            ),
        )
        team_turn_ctx = replace(
            team_turn_ctx,
            transient_enrichment_items=await with_room_tree(
                team_turn_ctx.transient_enrichment_items,
                runtime.tool_context,
            ),
        )

        def stream(
            _runtime: PreparedResponseRuntime,
            active_event_ids: set[str],
            compaction_lifecycle: CompactionLifecycle | None,
            sinks: TurnSinks,
        ) -> AsyncIterator[StreamInputChunk]:
            return team_response_stream(
                team_spec,
                replace(
                    team_turn_ctx,
                    active_event_ids=frozenset(active_event_ids),
                    compaction_lifecycle=compaction_lifecycle,
                ),
                sinks=sinks,
            )

        # A configured team keeps the conversations it answers in its members' shared memory.
        queue_memory_persistence = (
            self.locked.memory_persistence(
                agent_name=agent_names,
                team_name=configured_team_name,
                config=runtime.tool_context.config,
                plugins=runtime.tool_context.plugins,
                hooks=runtime.tool_context.hooks,
                turn_id=request.turn_id,
                memory_exposures=runtime.tool_context._memory_exposures,
                session_id=target.session_id,
                execution_identity=execution_identity,
                prompt=memory_prompt,
                thread_history=memory_thread_history,
                user_id=request.user_id,
                hook_source=request.response_envelope.hook_source,
                origin=request.response_envelope.origin,
            )
            if configured_team_name is not None
            else None
        )
        persist_response_event_id = self.locked.build_persist_response_event_id_effect(
            session_id=target.session_id,
            scope=history_scope,
            execution_identity=execution_identity,
        )
        return _LockedTurn(
            request=request,
            response_kind="team",
            history_scope=history_scope,
            execution_identity=execution_identity,
            runtime=runtime,
            run_id=run_id,
            replaces_text=True,
            stream=stream,
            post_response_deps=lambda: self.locked.post_response_deps(
                request,
                queue_memory_persistence=queue_memory_persistence,
                persist_response_event_id=persist_response_event_id,
            ),
            team_member_names=team.member_names,
            team_mode=mode.value,
        )

    def _reply_tool_context(
        self,
        tool_context: ToolRuntimeContext,
        request: ResponseRequest,
        *,
        show_tool_calls: bool,
    ) -> ToolRuntimeContext:
        return replace(
            tool_context,
            tool_calls_shown=show_tool_calls
            and self.deps.delivery_gateway.allows_live_answer(
                request.response_envelope.origin,
                contact_turn=request.contact is not None,
            ),
            _memory_exposures=[],
            _matrix_reply_available=not request.allows_no_report,
        )

    async def _generate_and_settle(self, turn: _LockedTurn) -> None:
        """Generate a prepared turn's reply, streamed or delivered whole, and settle its lifecycle once."""
        request = turn.request
        if turn.collect_only or not self.deps.delivery_gateway.allows_live_answer(
            request.response_envelope.origin,
            contact_turn=request.contact is not None,
        ):
            use_streaming = False
        elif not request.unattended and _has_stopped_work():
            use_streaming = True
        else:
            streaming_decision = await self._run_cancellable_preparation(
                request,
                response_kind=turn.response_kind,
                coroutine=should_use_streaming(
                    self.locked.client(),
                    request.room_id,
                    requester_user_id=request.progress_requester_id,
                    enable_streaming=self.deps.runtime.config.defaults.enable_streaming,
                ),
            )
            if isinstance(streaming_decision, Owned):
                return
            use_streaming = streaming_decision
        if (
            use_streaming
            and request.unattended
            and (handle := current_span()) is not None
            and handle.reply.placeholder_only
            and handle.reply.event_id is None
        ):
            # The outbox owns the frozen create. Collect unless recovery bound it during preparation.
            if (reply := await handle.runtime.store.replies.load(handle.reply_id)) is not None:
                handle.note_reply(reply)
            use_streaming = handle.reply.event_id is not None
        if request.pipeline_timing is not None:
            request.pipeline_timing.note(
                response_kind="agent" if turn.response_kind == "ai" else "team",
                used_streaming=use_streaming,
            )
        # The turn driver writes the turn's record; this runner reads how it ended.
        telemetry = TurnTelemetry(
            self.deps.runtime.config,
            turn.runtime.active_model_name,
            turn.runtime.budget_fallback_from,
            routing_metadata=turn.runtime.routing_metadata,
        )
        recorder = TurnRecorder(telemetry=telemetry)
        progress = TurnProgress()
        lifecycle = self.locked.build_lifecycle(
            request,
            response_kind=turn.response_kind,
            telemetry=telemetry,
            memory_exposures=turn.runtime.tool_context._memory_exposures,
            authored_turn=turn.authored_turn,
        )

        # Set once the turn's generation returned a delivery; a turn cut short later, such as by a Stop during
        # message:before_response, has a completed record but did not deliver it.
        generated = False

        def build_post_response_outcome(_final_delivery_outcome: FinalDeliveryOutcome) -> ResponseOutcome:
            return ResponseOutcome(
                response_run_id=recorder.run_id or turn.run_id,
                # A turn that never returned a delivery was cut short, even when its record completed first.
                run_succeeded=generated and recorder.outcome == "completed",
                response_target=turn.runtime.tool_context.target,
                thread_summary_message_count_hint=self.locked.thread_summary_message_count_hint(request),
                thread_summary_entity_name=self.deps.agent_name,
                turn_disallows_tools=turn.runtime.tool_context.turn_restrictions.no_tools,
            )

        async with self._turn_dispatch_scope(turn, progress=progress) as dispatched:

            async def generate(_message_id: str | None) -> FinalDeliveryOutcome:
                nonlocal generated
                delivery = await self._deliver_turn(
                    dispatched,
                    use_streaming=use_streaming,
                    recorder=recorder,
                    response_identity=lifecycle.identity,
                    progress=progress,
                )
                # Only a participation check that chose to stay silent ends a turn declined.
                if (
                    request.participation is not None
                    and request.participation.decline_reaction is not None
                    and delivery.ending == DECLINED.ending
                ):
                    await self.deps.delivery_gateway.send_judgment_reaction(
                        turn_id=request.response_envelope.source_event_id,
                        room_id=request.room_id,
                        event_id=request.sources.logical_source_event_ids[-1],
                        key=request.participation.decline_reaction,
                        kind="participation_decline",
                    )
                generated = True
                return delivery

            outcome = await self.locked.run_and_settle_locked_response(
                request,
                lifecycle=lifecycle,
                progress=progress,
                response_function=generate,
                build_post_response_outcome=build_post_response_outcome,
                post_response_deps=dispatched.post_response_deps,
                approval_suspension_handler=lambda pause: self.approvals.suspend_for_approval(
                    _paused_with_committed_presentation(
                        pause,
                        show_tool_calls=dispatched.runtime.show_tool_calls,
                        silent=request.response_envelope.origin.silent,
                    ),
                    request=request,
                    target=dispatched.runtime.tool_context.target,
                    execution_identity=dispatched.execution_identity,
                    entity_kind="agent" if dispatched.response_kind == "ai" else "team",
                    history_scope=dispatched.history_scope,
                    show_tool_calls=dispatched.runtime.show_tool_calls,
                    team_member_names=dispatched.team_member_names,
                    team_mode=dispatched.team_mode,
                    budget_fallback_from=dispatched.runtime.budget_fallback_from,
                    routing_metadata=dispatched.runtime.routing_metadata,
                ),
                participation=dispatched.runtime.participation,
                reply_session=ReplySession(dispatched.history_scope, dispatched.runtime.tool_context),
                goal_recorder=recorder if request.owner_run is not None else None,
            )
        self.locked.queue_fallback_login_notice(request, outcome)

    @asynccontextmanager
    async def _turn_dispatch_scope(
        self,
        turn: _LockedTurn,
        *,
        progress: TurnProgress,
    ) -> AsyncIterator[_LockedTurn]:
        """Bind an agent turn's CLI approval publication to its reply; a team turn's members ask through its leader."""
        if turn.response_kind != "ai":
            yield turn
            return
        async with self.approvals.cli_approval_scope(
            turn.runtime,
            request=turn.request,
            progress=progress,
            history_scope=turn.history_scope,
        ) as runtime:
            yield replace(turn, runtime=runtime)

    async def _deliver_turn(  # noqa: C901
        self,
        turn: _LockedTurn,
        *,
        use_streaming: bool,
        recorder: TurnRecorder,
        response_identity: ResponseIdentity,
        progress: TurnProgress,
    ) -> FinalDeliveryOutcome:
        """Run the turn's stream into its reply: streamed as it grows, or collected and delivered whole."""
        request = turn.request
        active_event_ids = await self._active_response_event_ids(request.room_id)
        handle = current_span()
        assert handle is not None, "a turn delivers once its reply is claimed"
        # The automatic compactions this reply runs, which its writes carry; the span keeps them for its ending note.
        compactions = handle.compactions
        compaction_lifecycle = self._build_compaction_lifecycle(
            target=turn.runtime.tool_context.target,
            request=request,
            compactions=compactions,
        )
        # The caller-owned collectors stay live: the gateway snapshots the run metadata as the stream ends.
        run_metadata_content: dict[str, Any] = {}
        tool_trace: list[ToolTraceEntry] = []

        def note_resolved_model(model_name: str) -> None:
            if recorder.telemetry is not None:
                recorder.telemetry.model_name = model_name
            handle.set_reply_model(model_payload(self.deps.runtime.config, model_name))

        def response_event_for_snapshot() -> str | None:
            # An interrupted attempt may be stored before we know that its provisional reply will be retired.
            if request.unattended and handle.can_retire_progress() and not current_span_stopped():
                return None
            return current_reply_event_id()

        completed: list[CompletedAttempt] = []
        sinks = TurnSinks(
            on_completed=completed.append,
            turn_recorder=recorder,
            run_metadata_collector=run_metadata_content,
            on_model_resolved=note_resolved_model,
            active_model=lambda: handle.reply_model,
            response_event_id=response_event_for_snapshot,
            stopped_by_user=current_span_stopped,
            live_ai_run=handle.ai_run_progress,
            prior_provider_calls=await prior_provider_calls(
                partial(self.deps.state_writer.create_storage, turn.execution_identity, scope=turn.history_scope),
                request.response_envelope.target.session_id,
                request.matrix_run_metadata,
                include_members=turn.response_kind == "team",
            ),
        )

        def response_stream() -> AsyncIterator[StreamInputChunk]:
            return turn.stream(turn.runtime, active_event_ids, compaction_lifecycle, sinks)

        def final_extra_content() -> dict[str, Any] | None:
            # A turn that published no run metadata still names the run the record holds.
            fallback = ai_run_extra_content_from_metadata(recorder.run_metadata) or {}
            published = dict(run_metadata_content)
            ai_run = published.get(AI_RUN_METADATA_KEY)
            # A failure that stored no run publishes only its status and model, so the reply keeps the prepared
            # context and compaction its record holds; a stored run's metadata replaces the record's.
            if fallback and ai_run is not None and "run_id" not in ai_run:
                published[AI_RUN_METADATA_KEY] = {**fallback[AI_RUN_METADATA_KEY], **ai_run}
            entries = compactions.content()
            compaction_content = {COMPACTIONS_CONTENT_KEY: entries} if entries is not None else {}
            resolved_content = (
                {RESOLVED_IN_TURN_KEY: True} if _thread_resolved_in_turn(turn.runtime.tool_context) else {}
            )
            return merge_response_extra_content(
                {**fallback, **published, **compaction_content, **resolved_content} or None,
                request.attachment_ids,
            )

        # The turn's tool calls note how long they waited for a worker to start in the reply's timing.
        with bind_reply_pipeline_timing(request.pipeline_timing):
            if use_streaming:
                outcome = await self._deliver_streamed(
                    turn,
                    response_stream,
                    response_identity=response_identity,
                    run_metadata_content=run_metadata_content,
                    final_extra_content=final_extra_content,
                    recorder=recorder,
                    progress=progress,
                )
            else:
                outcome = await self._deliver_collected(
                    turn,
                    response_stream,
                    response_identity=response_identity,
                    tool_trace=tool_trace,
                    compactions=compactions,
                    final_extra_content=final_extra_content,
                    recorder=recorder,
                    progress=progress,
                )
        if (
            outcome.ending == Failed(FailureCause.NOTHING_TO_SHOW)
            and not outcome.is_visible_response
            and recorder.outcome == "completed"
            and (recorder.model_call_limit_reached or reply_ended_for_follow_up())
        ):
            # The run ended cleanly without visible output, so retire its placeholder without a failure note.
            return FinalDeliveryOutcome(
                ending=Completed(),
                tool_trace=outcome.tool_trace,
                extra_content=outcome.extra_content,
            )
        if completed and (login_fallback := completed[-1].login_fallback) is not None:
            return replace(outcome, login_fallback=login_fallback)
        return outcome

    async def _deliver_generated_final(
        self,
        request: FinalDeliveryRequest,
        progress: TurnProgress,
        tool_context: ToolRuntimeContext | None,
    ) -> FinalDeliveryOutcome:
        # A live CLI wait resumes in place, so the original turn (not a resume span) can own an approval's FINAL.
        handle = current_span()
        if handle is not None and handle.reply.approval_id is not None:
            claimed = await self.approvals.checkpoint_final_exposures(
                handle.reply.approval_id,
                handle.span_id,
                request.identity,
                tool_context,
            )
            if claimed is None:
                return FinalDeliveryOutcome(ending=AwaitingApproval())
        progress.note_delivery_started()
        return await self.deps.delivery_gateway.deliver_final(request)

    async def _deliver_streamed(
        self,
        turn: _LockedTurn,
        response_stream: Callable[[], AsyncIterator[StreamInputChunk]],
        *,
        response_identity: ResponseIdentity,
        run_metadata_content: dict[str, Any],
        final_extra_content: Callable[[], dict[str, Any] | None],
        recorder: TurnRecorder,
        progress: TurnProgress,
    ) -> FinalDeliveryOutcome:
        """Stream the turn into its reply and finalize what the stream left."""
        request = turn.request
        runtime = turn.runtime
        label = "Bot" if turn.response_kind == "ai" else "Team"
        # What the reply showed before this stream, which its terminal handling continues from.
        shown_event_id = existing_event_id(request)
        participation = runtime.participation
        try:
            async with response_typing_indicator(
                self.locked.client(),
                request,
                response_run_id=turn.run_id,
                participation=participation,
                active_runs=self.active_runs,
            ):
                completion = await self.deps.delivery_gateway.deliver_stream(
                    StreamingDeliveryRequest(
                        target=runtime.tool_context.target,
                        identity=response_identity,
                        response_stream=self.deps.tool_runtime.stream_in_context(
                            tool_context=runtime.tool_context,
                            stream_factory=response_stream,
                        ),
                        existing_event_id=shown_event_id,
                        adopt_existing_placeholder=_shows_placeholder(request),
                        # Progress writes read the live metadata; the final write gets its own settled snapshot.
                        extra_content=ChainMap(
                            merge_response_extra_content(None, request.attachment_ids) or {},
                            run_metadata_content,
                        ),
                        replaces_text=turn.replaces_text,
                        pipeline_timing=request.pipeline_timing,
                        visible_event_id_callback=progress.note_delivery_started,
                        visible_progress_callback=self.lifecycle_coordinator.visible_progress_callback(
                            runtime.tool_context.target,
                        ),
                        pending_mid_turn_callback=self.lifecycle_coordinator.pending_mid_turn_callback(
                            runtime.tool_context.target,
                        ),
                        placeholder_ready=None if participation is None else participation.wait_for_approval,
                        resolved_in_turn=lambda: _thread_resolved_in_turn(runtime.tool_context),
                    ),
                )
                if request.pipeline_timing is not None:
                    request.pipeline_timing.mark("streaming_complete")
                try:
                    _raise_if_process_shutdown()
                except asyncio.CancelledError:
                    if completion.record_live_presentation is not None:
                        await completion.record_live_presentation()
                    raise
                if participation is not None and participation.is_silent:
                    return participation_silence(participation)
                delivery = await self._deliver_generated_final(
                    FinalDeliveryRequest(
                        target=runtime.tool_context.target,
                        stream_completion=completion,
                        identity=response_identity,
                        extra_content=final_extra_content(),
                        empty_reply_text=model_call_limit_notice(recorder, quiet=request.allows_no_report),
                        run_succeeded=recorder.outcome == "completed",
                        existing_event_id=shown_event_id,
                        allow_new_terminal_message=None if participation is None else lambda: participation.approved,
                    ),
                    progress,
                    runtime.tool_context if request.contact is None else None,
                )
                self._note_final_delivery_timing(request, delivery)
        except asyncio.CancelledError as exc:
            log_cancelled_response(
                self.deps.logger,
                exc=exc,
                message_id=shown_event_id,
                restart_message=f"{label} streaming response interrupted by sync restart",
                user_stop_message=f"{label} streaming response cancelled by user",
                interrupted_message=f"{label} streaming response interrupted — traceback for diagnosis",
            )
            raise

        return delivery

    async def _deliver_collected(
        self,
        turn: _LockedTurn,
        response_stream: Callable[[], AsyncIterator[StreamInputChunk]],
        *,
        response_identity: ResponseIdentity,
        tool_trace: list[ToolTraceEntry],
        compactions: ReplyCompactions,
        final_extra_content: Callable[[], dict[str, Any] | None],
        recorder: TurnRecorder,
        progress: TurnProgress,
    ) -> FinalDeliveryOutcome:
        """Collect the turn's stream into one reply, then deliver it whole."""
        request = turn.request
        runtime = turn.runtime
        label = "Non-streaming" if turn.response_kind == "ai" else "Team non-streaming"

        async def collect() -> str:
            # Hidden tool calls still separate the text around them, as a streamed reply shows it.
            presentation = CollectedStreamPresentation(
                show_tool_calls=runtime.show_tool_calls,
                track_hidden_tools=True,
                replaces_text=turn.replaces_text,
                preview_limits=runtime.tool_context.config.defaults.tool_trace_preview.to_limits(),
            )
            # A compaction sits where the collected reply stands; the one final message carries the entries.
            compactions.bind(presentation)
            try:
                body, collected_trace = await collect_streamed_response_content(
                    response_stream(),
                    presentation=presentation,
                )
            finally:
                compactions.unbind()
            tool_trace.extend(collected_trace)
            return body

        try:
            async with response_typing_indicator(
                self.locked.client(),
                request,
                response_run_id=turn.run_id,
                participation=runtime.participation,
                # A contact turn never streams, so only this collected delivery shows its receipt.
                contact_receipt=lambda: self._send_contact_receipt(request),
                active_runs=self.active_runs,
            ):
                with tool_runtime_context(runtime.tool_context):
                    response_text = await collect()
            _raise_if_process_shutdown()
        except asyncio.CancelledError as exc:
            log_cancelled_response(
                self.deps.logger,
                exc=exc,
                message_id=existing_event_id(request),
                restart_message=f"{label} response interrupted by sync restart",
                user_stop_message=f"{label} response cancelled by user",
                interrupted_message=f"{label} response interrupted — traceback for diagnosis",
            )
            raise

        if runtime.participation is not None and runtime.participation.is_silent:
            return participation_silence(runtime.participation)
        delivery = await self._deliver_generated_final(
            FinalDeliveryRequest(
                target=runtime.tool_context.target,
                existing_event_id=existing_event_id(request),
                response_text=response_text,
                identity=response_identity,
                tool_trace=tool_trace if runtime.show_tool_calls else None,
                hidden_tool_trace=(
                    tuple(tool_trace) if request.response_envelope.origin.silent and not runtime.show_tool_calls else ()
                ),
                extra_content=final_extra_content(),
                empty_reply_text=model_call_limit_notice(recorder, quiet=request.allows_no_report),
                run_succeeded=recorder.outcome == "completed",
            ),
            progress,
            runtime.tool_context if request.contact is None else None,
        )
        self._note_final_delivery_timing(request, delivery)
        return delivery

    def _model_scope(
        self,
        target: MessageTarget,
        *,
        explicit: str | None = None,
        planned: str | None = None,
    ) -> ModelScope:
        return ModelScope(
            entity=self.deps.agent_name,
            room_id=target.room_id,
            thread_id=target.resolved_thread_id,
            explicit=explicit,
            planned=planned,
        )

    @timed("prepare_response_runtime")
    async def prepare_response_runtime(
        self,
        request: ResponseRequest,
        *,
        show_tool_calls: bool,
        active_model_name: str | None = None,
        planned_model_name: str | None = None,
        participation: ParticipationGate | None = None,
    ) -> PreparedResponseRuntime:
        """Resolve shared runtime context for one streaming or non-streaming response."""
        resolved_target = request.response_envelope.target
        media_inputs = request.media or MediaInputs()
        resolved_model_prompt = request.model_prompt or request.prompt
        turn_model = resolve_turn_model(
            self.deps.runtime.config,
            self.deps.runtime_paths,
            self._model_scope(
                resolved_target,
                explicit=active_model_name if active_model_name is not None else request.scheduled_model,
                planned=planned_model_name,
            ),
            self._turn_budget(request),
        )
        active_model_name = turn_model.model_name
        tool_context = self.deps.tool_runtime.build_turn_context(
            resolved_target,
            user_id=request.user_id,
            active_model_name=active_model_name,
            attachment_ids=request.attachment_ids,
            fork_parent_scopes=_request_fork_parent_scopes(request, resolved_target),
            correlation_id=correlation_id_for_request(request),
            source_envelope=request.response_envelope,
            turn_id=request.turn_id,
        )
        return PreparedResponseRuntime(
            media_inputs=media_inputs,
            model_prompt=resolved_model_prompt,
            active_model_name=active_model_name,
            show_tool_calls=show_tool_calls,
            tool_context=self._reply_tool_context(tool_context, request, show_tool_calls=show_tool_calls),
            participation=participation,
            budget_fallback_from=turn_model.budget_fallback_from,
        )

    async def generate_response(self, request: ResponseRequest) -> SourceFate:
        """Generate and send/edit an agent response with lifecycle locking; return what it did with its sources."""
        request = self.locked.with_contact(request)
        return await self._run_locked_response_lifecycle(
            request,
            response_kind="ai",
            locked_operation=lambda: self._run_locked_turn(
                request,
                team=None,
                participation=(
                    None
                    if request.disposition and request.disposition.fixed_reply
                    else _participation_for_request(
                        request,
                        self.deps.runtime.config,
                        self.deps.runtime_paths,
                        config_provider=lambda: self.deps.runtime.config,
                    )
                ),
            ),
        )

    async def _end_unprepared_turn(
        self,
        request: ResponseRequest,
        error: Exception,
        participation: ParticipationGate,
    ) -> SourceFate:
        """Quietly end a turn whose preparation failed before its participation decision, as its failed check."""
        self.deps.logger.error("Response preparation skipped before participation", error=str(error), exc_info=error)
        claimed = await self._end_unanswered(
            request,
            participation_silence(participation),
            response_kind="ai",
            post_response_outcome=ResponseOutcome(run_succeeded=False),
        )
        # Without a claimed reply, nothing settles the sources but their caller.
        return Owned() if claimed else Unclaimed(UnclaimedReason.DECLINED)

    def _cold_cache_route(
        self,
        request: ResponseRequest,
        runtime_model: TurnModel,
        thread_id: str | None,
    ) -> tuple[ColdCacheConfig, str] | None:
        """Return the model-assisted routing option, without handing any text to a judge."""
        if request.response_envelope.origin.restrictions.no_tools:
            return None
        config = self.deps.runtime.config
        agent = config.agents.get(self.deps.agent_name)
        if (
            agent is None
            # Scheduled, thread, and room choices are explicit, and an earlier switch is a thread choice.
            or runtime_model.overridden
            or runtime_model.model_name != agent.model
            # Only a thread can be switched for good.
            or thread_id is None
            # A regenerated or resumed answer follows one the agent model just gave.
            or request.edit_regeneration
            or _has_stopped_work()
            # The judge cannot see media, and the cheap model may not read it.
            or request.has_media
        ):
            return None
        return cold_cache(config, self.deps.agent_name)

    async def _cold_cache_model(
        self,
        request: ResponseRequest,
        *,
        runtime_model: TurnModel,
        thread_id: str | None,
    ) -> str:
        """Let a judge move a thread whose prompt cache went cold to the agent's cheap model."""
        resolved_model = runtime_model.model_name
        cold_cache_route = self._cold_cache_route(request, runtime_model, thread_id)
        if cold_cache_route is None:
            return resolved_model
        assert thread_id is not None
        config = self.deps.runtime.config
        settings, cheap_model = cold_cache_route
        selected = await select_cold_cache_model(
            settings,
            config=config,
            runtime_paths=self.deps.runtime_paths,
            agent_name=self.deps.agent_name,
            agent_model=resolved_model,
            cheap_model=cheap_model,
            # The run's stored session is loaded later, after the model is selected.
            idle_seconds=idle_seconds_before_turn(
                request.thread_history,
                agent_user_id=self.deps.matrix_full_id,
                source_event_ids=request.sources.logical_source_event_ids,
                now=time.time(),
            ),
            context=self.locked.judgment_context(request),
            prompt=request.prompt,
        )
        if selected == resolved_model:
            return selected
        try:
            # The thread stays on the cheap model, like a `!model` choice, until someone changes it.
            set_thread_model_override(
                self.deps.runtime_paths,
                thread_id=thread_id,
                model_name=selected,
                entity_names=(self.deps.agent_name,),
                config=config,
            )
        except OSError:
            # The switch is an optimization, so a failed save must not fail the reply.
            self.deps.logger.warning("cold_cache_switch_save_failed", thread_id=thread_id, exc_info=True)
            return resolved_model
        return selected

    async def _authorized_after_authored_offer(self, request: ResponseRequest, handle: SpanHandle) -> bool:
        """Recheck ordinary access only for an unclaimed turn."""
        still_authorized = await self.locked.request_remains_authorized(request)
        _raise_if_stopped(handle)
        return still_authorized

    async def _prepare_agent_turn(  # noqa: C901, PLR0915 - ordered planning, authored admission, and stream preparation
        self,
        request: ResponseRequest,
        *,
        source_request: ResponseRequest,
        authored_registry: HookRegistry | None,
        runtime_model: TurnModel,
        history_scope: HistoryScope,
        execution_identity: ToolExecutionIdentity,
        participation: ParticipationGate | None,
    ) -> _LockedTurn | _AuthoredFixed | Suppressed:
        """Prepare an admitted agent turn: its model, runtime, effects, and the stream that runs it."""
        config = self.deps.runtime.config
        kickoff = await contact_kickoff_item(config, self.deps.runtime_paths, request.response_envelope)
        if kickoff is not None:
            request = replace(request, transient_enrichment_items=(*request.transient_enrichment_items, kickoff))
        memory_prompt, memory_thread_history, model_prompt_text, model_thread_history = (
            prepare_memory_and_model_context(
                request.prompt,
                request.thread_history,
                config=config,
                runtime_paths=self.deps.runtime_paths,
                timezone=entity_timezone(config, self.deps.agent_name),
                model_prompt=request.model_prompt,
            )
        )
        normalized_request = replace(
            request,
            prompt=memory_prompt,
            model_prompt=model_prompt_text,
            thread_history=model_thread_history,
            media=request.media or MediaInputs(),
        )
        session_id = request.response_envelope.target.session_id
        handle = current_span()
        assert handle is not None
        origin = f"turn:{handle.reply_id}:{handle.span.delivery_id}"
        replay = handle.span.kind is rl.SpanKind.REPLAY
        store = (
            self.deps.runtime.orchestrator.workflow_engine.store if replay and not request.requires_model_loop else None
        )
        saved = await asyncio.to_thread(store.run_at_origin, origin) if store is not None else None
        plan = (
            None
            if saved
            else await resolve_turn_plan(
                self.deps.tool_runtime,
                request,
                runtime_model,
                execution_identity,
                participation=participation,
                replay=replay,
            )
        )
        selection = None if request.requires_model_loop else saved or (plan.workflow if plan else None)
        planned_model = plan.model_name if plan else None
        admission = None
        # Turns that still need a judge cannot identify their route without first sending the text to a model.
        offer_authored = (
            not request.requires_model_loop
            and selection is None
            and history_scope.kind != "team"
            and authored_registry is not None
            and (planned_model is not None or self._cold_cache_route(request, runtime_model, request.thread_id) is None)
        )
        if offer_authored:
            admission = await offer_authored_turn(
                self.locked,
                source_request,
                request,
                registry=authored_registry,
                model_scope=self._model_scope(
                    request.response_envelope.target,
                    explicit=request.scheduled_model,
                    planned=planned_model,
                ),
                budget=replace(self._turn_budget(request), log_fallback=False),
                participation=participation,
                span_id=handle.span_id,
            )
            if admission is not None and admission.reply is not None:
                # Finish recording the acceptance even if this preparation task is cancelled.
                accepted = await run_coroutine_until_complete(handle.runtime.decide(handle, rl.accept_authored_reply))
                _raise_if_stopped(handle)
                if not accepted.transition.applied:
                    return Suppressed(Suppression.HOOK)
                return _AuthoredFixed(request, FixedReply(admission.reply.text), admission.turn)
            _raise_if_stopped(handle)
            # A declined callback or unavailable proof may have outlasted the requester's ordinary grant.
            if not await self._authorized_after_authored_offer(request, handle):
                return Suppressed(Suppression.AUTHORIZATION_REVOKED)
        _queue_ordinary_prompt_title(source_request)
        # Even an authored proof that withholds the callback can outlast the locked model snapshot.
        active_model_name = (
            None
            if selection or planned_model or offer_authored
            else await self._cold_cache_model(request, runtime_model=runtime_model, thread_id=request.thread_id)
        )
        if request.pipeline_timing is not None:
            request.pipeline_timing.mark("response_runtime_start")
        runtime = await self.prepare_response_runtime(
            normalized_request,
            show_tool_calls=self._turn_show_tool_calls(),
            active_model_name=active_model_name,
            planned_model_name=planned_model,
            participation=participation,
        )
        if plan is not None:
            runtime = replace(runtime, planned_agent_mode=plan.agent_mode, routing_metadata=plan.routing_metadata)
        self._set_span_reply_model(runtime.active_model_name if selection is None else None)
        if request.pipeline_timing is not None:
            request.pipeline_timing.mark("response_runtime_ready")
        # The other side drives a contact turn, so it writes no long-term memory.
        queue_memory_persistence = (
            None
            if request.contact is not None
            else self.locked.memory_persistence(
                agent_name=self.deps.agent_name,
                team_name=None,
                config=runtime.tool_context.config,
                plugins=runtime.tool_context.plugins,
                hooks=runtime.tool_context.hooks,
                turn_id=request.turn_id,
                memory_exposures=runtime.tool_context._memory_exposures,
                session_id=session_id,
                execution_identity=execution_identity,
                prompt=memory_prompt,
                thread_history=memory_thread_history,
                user_id=request.user_id,
                hook_source=request.response_envelope.hook_source,
                origin=request.response_envelope.origin,
            )
        )
        queue_skill_review = self._response_skill_review(
            request,
            session_id=session_id,
            execution_identity=execution_identity,
        )
        persist_response_event_id = self.locked.build_persist_response_event_id_effect(
            session_id=session_id,
            scope=history_scope,
            execution_identity=execution_identity,
        )
        run_id = str(uuid5(NAMESPACE_URL, origin)) if selection is not None else str(uuid4())

        async def stream(
            runtime: PreparedResponseRuntime,
            active_event_ids: set[str],
            compaction_lifecycle: CompactionLifecycle | None,
            sinks: TurnSinks,
        ) -> AsyncIterator[StreamInputChunk]:
            pipeline_timing = normalized_request.pipeline_timing
            if pipeline_timing is not None:
                pipeline_timing.mark("knowledge_access_start")
            knowledge_resolution = await self.deps.knowledge_access.resolve_for_agent_async(
                self.deps.agent_name,
                execution_identity=runtime.tool_context.execution_identity,
            )
            if pipeline_timing is not None:
                pipeline_timing.mark("knowledge_access_ready")
            ctx = self._agent_turn_context(
                normalized_request,
                runtime=runtime,
                run_id=run_id,
                active_event_ids=active_event_ids,
                knowledge=knowledge_resolution.knowledge,
                transient_enrichment_items=append_knowledge_availability_enrichment(
                    normalized_request.transient_enrichment_items,
                    knowledge_resolution.unavailable,
                ),
                compaction_lifecycle=compaction_lifecycle,
            )
            ctx = replace(
                ctx,
                transient_enrichment_items=await with_room_tree(ctx.transient_enrichment_items, runtime.tool_context),
            )
            ctx = await self._with_room_activity(ctx)
            response_stream = stream_agent_response(ctx, self.deps.runtime_paths, self.deps.runtime.config, sinks=sinks)
            async with closing_async_stream(response_stream):
                async for chunk in response_stream:
                    yield chunk

        return _LockedTurn(
            request=request,
            response_kind="ai",
            history_scope=history_scope,
            execution_identity=execution_identity,
            runtime=runtime,
            run_id=run_id,
            stream=stream
            if selection is None
            else partial(
                stream_workflow_reply,
                request=normalized_request,
                origin=origin,
                run_id=run_id,
                selection=selection,
                history_scope=history_scope,
                matrix_metadata=_turn_run_metadata(request),
                storage=partial(self.deps.state_writer.create_storage, execution_identity, scope=history_scope),
            ),
            collect_only=selection is not None,
            authored_turn=(
                admission.turn
                if admission is not None
                and admission.config is runtime.tool_context.config
                and admission.turn.model_name == runtime.active_model_name
                else None
            ),
            post_response_deps=lambda: self.locked.post_response_deps(
                request,
                queue_memory_persistence=queue_memory_persistence,
                queue_skill_review=queue_skill_review,
                persist_response_event_id=persist_response_event_id,
            ),
        )
