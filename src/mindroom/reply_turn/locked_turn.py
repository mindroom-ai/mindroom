"""The locked turn every reply shares: its settlement, its effects, and what its owners read of it.

The response runner prepares agent and team turns and the approval continuation runner resumes paused ones; both settle
through ``LockedTurns``, which knows neither, so the dependency between them runs one way.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from contextvars import Context
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from mindroom import reply_lifecycle as rl
from mindroom.ai_policy import entity_ai_policy_scope
from mindroom.ai_run_metadata import model_payload
from mindroom.ai_runtime import bind_mid_turn_conversation_context, follow_up_sources
from mindroom.authorization import classify_responder_candidates_from_cached_room
from mindroom.automations.steps import is_automation_hook_source
from mindroom.background_tasks import create_background_task
from mindroom.cancellation import classify_cancel_source, current_task_is_process_shutdown
from mindroom.contacts.turns import contact_room
from mindroom.conversation_resolver import read_fresh_thread_history
from mindroom.conversation_state_writer import session_started_on_creation
from mindroom.delivery_gateway import ResponseIdentity, SendTextRequest
from mindroom.entity_resolution import current_internal_sender_ids
from mindroom.error_handling import StructuredReplyError, log_reply_error, model_error_labels
from mindroom.failure_text import failure_text
from mindroom.final_delivery import (
    AwaitingApproval,
    Cancelled,
    Completed,
    Failed,
    FailureCause,
    FinalDeliveryOutcome,
    Owed,
    Suppressed,
    Suppression,
    TurnProgress,
)
from mindroom.goal_admission import finish_goal_turn
from mindroom.judgment.conversation import conversation_context_before_sources
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.matrix.thread_diagnostics import is_thread_history_degraded
from mindroom.matrix.thread_forks import has_deferred_cross_room_fork
from mindroom.memory.contracts import MemoryBackendUnavailableError, MemoryPolicyError
from mindroom.memory.functions import (
    MemorySource,
    allows_completed_conversation_write,
    completed_conversation_destination,
    memory_capabilities,
    store_conversation_memory,
)
from mindroom.providers.login_notices import (
    connections_model_accounts_url,
    disconnected_notice_sent,
    fallback_provider_for_model,
    format_fallback_login_notice,
    mark_disconnected_notice_sent,
)
from mindroom.reply_scope import current_span, release_decision, suppress_decision
from mindroom.reply_turn.request import (
    correlation_id_for_request,
    reply_authorization_entity_names,
    requester_remains_authorized,
)
from mindroom.requester_identity import canonical_human_requester_id
from mindroom.response_attempt import (
    ResponseAttemptDeps,
    ResponseAttemptRequest,
    ResponseAttemptRunner,
    SpanAttempt,
    add_stop_button_if_wanted,
    run_cancellable_span_work,
)
from mindroom.response_lifecycle import ResponseLifecycle, ResponseLifecycleDeps
from mindroom.response_turn import ResponsePausedForApproval
from mindroom.run_metadata_keys import CONTINUED_RUNS_METADATA_KEY
from mindroom.streaming import PausePresentationError, StreamingDeliveryError
from mindroom.thread_summary.schedule import thread_summary_message_count_hint
from mindroom.thread_utils import is_uncontested_responder
from mindroom.turn_origin import TurnIntent

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping, Sequence
    from datetime import datetime

    import nio
    import structlog

    from mindroom.bot_runtime_view import BotRuntimeView
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.conversation_resolver import ConversationResolver
    from mindroom.conversation_state_writer import ConversationStateWriter, ReplySession
    from mindroom.delivery_gateway import DeliveryGateway
    from mindroom.event_journal.approval_store import ApprovalStore
    from mindroom.final_delivery import TurnEnd
    from mindroom.history.turn_recorder import TurnRecorder
    from mindroom.history.types import HistoryScope
    from mindroom.hooks.context import HookBindings
    from mindroom.judgment.state import JudgmentMessage
    from mindroom.knowledge.refresh_scheduler import KnowledgeRefreshScheduler
    from mindroom.knowledge.utils import KnowledgeAccessSupport
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.memory.contracts import MemoryExposure
    from mindroom.message_target import MessageTarget
    from mindroom.participation import ParticipationGate
    from mindroom.post_response_effects import PostResponseEffectsDeps, PostResponseEffectsSupport, ResponseOutcome
    from mindroom.reply_scope import ReplyRuntime, SpanHandle
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.response_payload_preparation import ResponsePayloadPreparer
    from mindroom.run_telemetry import TurnTelemetry
    from mindroom.tool_system.plugins import ConfigPlugins
    from mindroom.tool_system.runtime_context import ToolRuntimeSupport
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity
    from mindroom.turn_origin import TurnOrigin

__all__ = ["DECLINED", "LockedTurns", "ReplyTurnDeps", "existing_event", "existing_event_id", "participation_silence"]


def existing_event(request: ResponseRequest) -> tuple[str | None, bool]:
    """Return the event this response writes over, and whether that event is a placeholder rather than an answer.

    Inside a span its reply's records say. Before the claim, the request names
    the event it was dispatched for: an interactive selection's acknowledgement
    is the placeholder its answer fills, while a regeneration or an approval
    resume replaces an answer.
    """
    handle = current_span()
    if handle is None:
        event_id = request.existing_event_id
        return event_id, event_id is not None and request.interactive_span_id is not None
    reply = handle.reply
    replaces_answer = handle.span.kind in {rl.SpanKind.REGENERATION, rl.SpanKind.APPROVAL_RESUME}
    return reply.event_id, reply.event_id is not None and (not replaces_answer or reply.placeholder_only)


def existing_event_id(request: ResponseRequest) -> str | None:
    """Return the event this response writes over, from its reply's records once claimed."""
    return existing_event(request)[0]


DECLINED = FinalDeliveryOutcome(ending=Suppressed(Suppression.PARTICIPATION_DECLINED))


def participation_silence(participation: ParticipationGate) -> FinalDeliveryOutcome:
    """Return how a turn its participation gate kept quiet ended: declined by its decision, or failed by its check."""
    if participation.is_declined:
        return DECLINED
    if participation.publication_failed:
        # The turn chose to answer and showed nothing yet, so it ends interrupted and its sources retry.
        return FinalDeliveryOutcome(ending=Cancelled("interrupted"))
    return FinalDeliveryOutcome(ending=Suppressed(Suppression.PARTICIPATION_FAILED))


@dataclass(frozen=True)
class ReplyTurnDeps:
    """The collaborators every owner of a reply turn shares: the response runner, its locked turns, and its approvals."""

    runtime: BotRuntimeView
    logger: structlog.stdlib.BoundLogger
    runtime_paths: RuntimePaths
    agent_name: str
    matrix_full_id: str
    resolver: ConversationResolver
    tool_runtime: ToolRuntimeSupport
    knowledge_access: KnowledgeAccessSupport
    delivery_gateway: DeliveryGateway
    post_response_effects: PostResponseEffectsSupport
    state_writer: ConversationStateWriter
    request_preparer: ResponsePayloadPreparer
    approval_store: ApprovalStore
    retry_approval_sources: Callable[[str, tuple[str, ...]], None]
    # Settles journal sources no reply took, delivering the replies their settlement ends.
    settle_ignored_sources: Callable[[tuple[str, ...]], Awaitable[None]]
    approval_runtime_generation: str
    redacted_history_events: Callable[[MessageTarget, tuple[str, ...]], Awaitable[Mapping[str, str | None]]]
    # This bot instance's owner of durable reply records.
    replies: ReplyRuntime


@dataclass
class LockedTurns:
    """Settle one locked reply turn and build what its settlement runs, for every owner of a reply turn."""

    deps: ReplyTurnDeps
    # Each turn whose run is inside its bracket here (None), or settled here leaving its end to its approval (how the
    # run ended). The approval's end takes the entry, so a run whose entry was taken while live ends nothing.
    _turn_ends: dict[str, TurnEnd | None] = field(default_factory=dict, init=False, repr=False)

    def take_turn_end(self, turn_id: str) -> TurnEnd | None:
        """Take a turn's end for its ended approval; return how the turn's run ended if it settled here.

        Leaving a room ends an approval while its run may still be live; taking the end keeps that run from ending the
        turn again.
        """
        return self._turn_ends.pop(turn_id, None)

    def pending_turn_end(self, turn_id: str) -> TurnEnd | None:
        """Read an approval's pending end without taking it from its owner."""
        return self._turn_ends.get(turn_id)

    def client(self) -> nio.AsyncClient:
        """Return the current Matrix client required for response coordination."""
        client = self.deps.runtime.client
        if client is None:
            msg = "Matrix client is not ready for response coordination"
            raise RuntimeError(msg)
        return client

    def with_contact(self, request: ResponseRequest) -> ResponseRequest:
        """Return the request carrying the contact whose room its room is or was, read once as the turn starts."""
        contact = contact_room(self.deps.runtime.config, self.deps.runtime_paths, request.room_id, self.deps.agent_name)
        return replace(request, contact=contact)

    def knowledge_refresh_scheduler(self) -> KnowledgeRefreshScheduler:
        """Return the runtime's knowledge refresh scheduler."""
        return self.deps.runtime.orchestrator.knowledge_refresh_scheduler

    def post_response_deps(
        self,
        request: ResponseRequest,
        *,
        queue_memory_persistence: Callable[[], None] | None = None,
        queue_skill_review: Callable[[str], Awaitable[None]] | None = None,
        persist_response_event_id: Callable[[str, str], Awaitable[None]] | None = None,
    ) -> PostResponseEffectsDeps:
        """Build post-response effect deps bound to one request's room."""
        return self.deps.post_response_effects.build_deps(
            room_id=request.room_id,
            membership_turn_id=request.response_envelope.source_event_id,
            queue_memory_persistence=queue_memory_persistence,
            queue_skill_review=queue_skill_review,
            # A reply that continues runs a restart cut short reports their usage too: undated, so budgets recount.
            notify_response_finished=self.response_finished_notifier(
                request.sources.logical_source_event_ids,
                request.user_id,
                None if CONTINUED_RUNS_METADATA_KEY in (request.matrix_run_metadata or {}) else request.requested_at,
            ),
            persist_response_event_id=persist_response_event_id,
        )

    def response_finished_notifier(
        self,
        source_event_ids: Sequence[str],
        requester_id: str | None,
        started_at: datetime | None,
    ) -> Callable[[float | None, bool], None]:
        """Return the callback that lets automations verify their runs and budgets add the reply's cost.

        ``requester_id`` is the requester the turn ran for, which its stored run names and whose spend the cost adds to.
        ``started_at`` is when the turn was requested, None when its cost cannot be dated.
        """
        orchestrator = self.deps.runtime.orchestrator

        def notify(cost_usd: float | None, succeeded: bool) -> None:
            try:
                orchestrator.automations.response_finished(source_event_ids, succeeded=succeeded)
            finally:
                orchestrator.budgets.response_finished(requester_id, cost_usd, started_at)

        return notify

    def _log_delivery_failure(self, *, response_kind: str, error: Exception) -> None:
        """Log one response delivery failure with its raw error text; the attempt runner logged its traceback."""
        self.deps.logger.error(
            "Error in response delivery",
            response_kind=response_kind,
            failure_reason=str(error),
            error_type=error.__class__.__name__,
        )

    def thread_summary_message_count_hint(self, request: ResponseRequest) -> int:
        """Return the thread's size after this reply, counted from the request's visible history; it can over-count."""
        return thread_summary_message_count_hint(
            request.thread_history,
            trusted_sender_ids=current_internal_sender_ids(self.deps.runtime.config, self.deps.runtime_paths),
        )

    def _conversation_memory_selector(
        self,
        config: Config,
        agent_name: str | list[str],
        team_name: str | None,
    ) -> str | None:
        # A paused turn keeps its original members, not the roster validated on reload.
        try:
            return completed_conversation_destination(config, agent_name, team_name=team_name)
        except ValueError:
            self.deps.logger.warning("Skipping memory write for incompatible team roster", team_name=team_name)
            return None

    def _report_memory_failure(self, selector: str) -> None:
        self.deps.logger.warning("memory_persistence_failed", selector=selector, operation="store_conversation")

    def conversation_memory_destination(
        self,
        *,
        agent_name: str | list[str],
        team_name: str | None,
        config: Config,
        plugins: ConfigPlugins,
        hook_source: str | None,
        origin: TurnOrigin,
        expected_destination: str | None = None,
    ) -> str | None:
        """Resolve the eligible write destination, never redirecting a checkpointed FINAL."""
        # Drafts and automated maintenance are not memory; a job follow-up prompt is an instruction to collect results.
        if (
            origin.restrictions.no_tools
            or is_automation_hook_source(hook_source)
            or origin.intent is TurnIntent.JOB_FOLLOW_UP
        ):
            return None
        selector = self._conversation_memory_selector(config, agent_name, team_name)
        if selector is None or (expected_destination is not None and selector != expected_destination):
            return None
        if expected_destination is not None and team_name is not None:
            # Recovery must agree with both the original members and the team's current roster.
            team = config.teams.get(team_name)
            if team is None or (
                team.agents != agent_name
                and self._conversation_memory_selector(config, team.agents, team_name) != selector
            ):
                return None

        try:
            capabilities = memory_capabilities(agent_name, config, self.deps.runtime_paths, plugins=plugins)
        except (MemoryPolicyError, MemoryBackendUnavailableError):
            self._report_memory_failure(selector)
            return None
        return selector if capabilities.stores_conversations else None

    def memory_persistence(
        self,
        *,
        agent_name: str | list[str],
        config: Config,
        plugins: ConfigPlugins,
        hooks: HookBindings | None = None,
        turn_id: str,
        memory_exposures: list[MemoryExposure] | None,
        team_name: str | None = None,
        session_id: str,
        execution_identity: ToolExecutionIdentity,
        prompt: str,
        thread_history: Sequence[ResolvedVisibleMessage],
        user_id: str | None,
        hook_source: str | None,
        origin: TurnOrigin,
        expected_destination: str | None = None,
    ) -> Callable[[], None] | None:
        """Build the completed-turn memory handoff, or None for a turn whose prompt is not memory."""
        selector = self.conversation_memory_destination(
            agent_name=agent_name,
            team_name=team_name,
            config=config,
            plugins=plugins,
            hook_source=hook_source,
            origin=origin,
            expected_destination=expected_destination,
        )
        if selector is None:
            return None

        async def save(source: MemorySource) -> None:
            # Pin the turn's destination, not permission to send data to it.
            live = self.deps.runtime.config
            with entity_ai_policy_scope(live, agent_name):
                if not allows_completed_conversation_write(selector, config, live):
                    return
                try:
                    await store_conversation_memory(
                        prompt,
                        agent_name,
                        session_id,
                        config,
                        self.deps.runtime_paths,
                        thread_history,
                        user_id,
                        execution_identity=execution_identity,
                        team_name=team_name,
                        source=source,
                    )
                except (MemoryPolicyError, MemoryBackendUnavailableError):
                    self._report_memory_failure(selector)

        def queue() -> None:
            # Preparation precedes recall and tools. Freeze only at completion, before the background task starts.
            source = MemorySource(
                plugins,
                hooks.room_state_events_querier if hooks is not None else None,
                hooks.room_state_snapshot_querier if hooks is not None else None,
                turn_id=turn_id,
                exposures=tuple(memory_exposures) if memory_exposures is not None else None,
            )
            create_background_task(
                save(source),
                name=f"memory_save_{agent_name if isinstance(agent_name, str) else 'team'}_{session_id}",
                owner=self.deps.runtime,
            )

        return queue

    async def request_remains_authorized(
        self,
        request: ResponseRequest,
        *,
        reply_entity_names: tuple[str, ...] = (),
    ) -> bool:
        """Recheck one requester after serialized lifecycle admission."""
        requester_id = request.response_envelope.requester_id
        config = self.deps.runtime.config
        if requester_remains_authorized(
            requester_id,
            request.room_id,
            owner_entity_name=self.deps.agent_name,
            config=config,
            runtime_paths=self.deps.runtime_paths,
            membership_index=self.deps.runtime.agent_reply_memberships,
            reply_entity_names=reply_entity_names,
        ):
            return True
        self.deps.logger.info(
            "response_suppressed_after_authorization_revocation",
            source_event_id=request.response_envelope.source_event_id,
            requester_id=requester_id,
            room_id=request.room_id,
            entity_names=reply_authorization_entity_names(config, self.deps.agent_name, reply_entity_names),
        )
        return False

    def build_persist_response_event_id_effect(
        self,
        *,
        session_id: str,
        scope: HistoryScope,
        execution_identity: ToolExecutionIdentity | None,
    ) -> Callable[[str, str], Awaitable[None]]:
        """Build the response-event persistence callback for one session-backed response."""

        async def persist_response_event_id(run_id: str, response_event_id: str) -> None:
            await self.deps.state_writer.apersist_response_event_id_in_session_run(
                execution_identity=execution_identity,
                scope=scope,
                session_id=session_id,
                run_id=run_id,
                response_event_id=response_event_id,
            )

        return persist_response_event_id

    async def refresh_model_history(
        self,
        request: ResponseRequest,
        *,
        exclude_event_id: str | None = None,
        include_cross_room_forks: bool = True,
    ) -> ResponseRequest:
        """Refresh history under the lock, deferring cross-room forks only for the route revision check."""
        has_cross_room_prefix = any(
            message.room_id not in (None, request.room_id) for message in request.thread_history
        )
        try:
            refreshed_history = await read_fresh_thread_history(
                self.deps.resolver,
                request.response_envelope.target,
                history_thread_id=request.selection_thread_id,
                requester_id=request.response_envelope.requester_id,
                include_cross_room_forks=include_cross_room_forks,
            )
        except Exception as exc:
            if request.requires_model_history_refresh or has_cross_room_prefix:
                raise
            self.deps.logger.warning(
                "Failed to refresh thread history after lock; continuing with existing history",
                room_id=request.room_id,
                thread_id=request.thread_id,
                error=str(exc),
            )
            return replace(request, requires_model_history_refresh=True)
        if refreshed_history is None:
            if request.requires_model_history_refresh:
                msg = "Required model history could not be refreshed after acquiring the lifecycle lock"
                raise RuntimeError(msg)
            return request
        if exclude_event_id is not None:
            filtered_history = [message for message in refreshed_history if message.event_id != exclude_event_id]
            if len(filtered_history) != len(refreshed_history):
                refreshed_history = replace(refreshed_history, messages=filtered_history)
        return replace(
            request,
            thread_history=refreshed_history,
            requires_model_history_refresh=has_deferred_cross_room_fork(refreshed_history),
        )

    async def refresh_mid_turn_context_for_approval(self, request: ResponseRequest) -> None:
        """Refresh steering eligibility and judge context because approvals bypass ordinary payload preparation."""
        self.bind_mid_turn_context(await self.refresh_model_history(request))

    def bind_mid_turn_context(self, request: ResponseRequest) -> None:
        """Bind who can steer the running reply and what public history the mid-turn judge may read."""
        bind_mid_turn_conversation_context(
            lambda: self.judgment_context(request),
            # Room competition follows live membership; thread participation follows the locked history and receipts.
            unmentioned_steer=partial(self._answers_unmentioned, request)
            if request.thread_id is None
            else self._answers_unmentioned(request),
        )

    def _answers_unmentioned(self, request: ResponseRequest) -> bool:
        """Use cached reply access and the locked history; never guess an ambiguous responder."""
        runtime, paths, client = self.deps.runtime, self.deps.runtime_paths, self.deps.runtime.client
        if client is None or (room := client.rooms.get(request.room_id)) is None:
            return False
        candidates = classify_responder_candidates_from_cached_room(
            room,
            request.response_envelope.requester_id,
            runtime.config,
            paths,
            runtime.agent_reply_memberships,
        )
        if candidates.pending or (
            request.thread_id is not None
            and (request.requires_model_history_refresh or is_thread_history_degraded(request.thread_history))
        ):
            return False
        return is_uncontested_responder(
            candidates.allowed,
            self.deps.matrix_full_id,
            runtime.config,
            paths,
            room_id=request.room_id,
            thread_history=request.thread_history if request.thread_id is not None else None,
        )

    def judgment_context(self, request: ResponseRequest) -> tuple[JudgmentMessage, ...] | None:
        """Return the public thread text judges read, or None until the history is refreshed."""
        if request.requires_model_history_refresh:
            return None
        return conversation_context_before_sources(
            request.thread_history,
            source_event_ids=request.sources.logical_source_event_ids,
            thread_id=request.thread_id,
            config=self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
        )

    async def _finalize_locked_outcome(
        self,
        lifecycle: ResponseLifecycle,
        final_delivery_outcome: FinalDeliveryOutcome,
        *,
        post_response_outcome: ResponseOutcome,
        post_response_deps: Callable[[], PostResponseEffectsDeps],
    ) -> None:
        """Finalize the lifecycle, reporting a cancellation that lands during finalization as the turn's ending."""
        try:
            await lifecycle.finalize(
                final_delivery_outcome,
                build_post_response_outcome=lambda _final_outcome: post_response_outcome,
                post_response_deps=post_response_deps,
            )
        except asyncio.CancelledError as exc:
            if current_task_is_process_shutdown():
                raise
            await lifecycle.finalize(
                replace(
                    final_delivery_outcome,
                    ending=Cancelled(classify_cancel_source(exc)),
                    event_id=final_delivery_outcome.final_visible_event_id,
                    is_visible_response=final_delivery_outcome.final_visible_event_id is not None,
                    delivery_kind=None,
                    interactive_metadata=None,
                ),
                build_post_response_outcome=lambda _final_outcome: post_response_outcome,
                post_response_deps=post_response_deps,
            )
            raise

    async def _attempt_outcome(
        self,
        request: ResponseRequest,
        *,
        target: MessageTarget,
        response_function: Callable[[str | None], Coroutine[Any, Any, FinalDeliveryOutcome]],
        approval_suspension_handler: Callable[[ResponsePausedForApproval], Awaitable[FinalDeliveryOutcome]] | None,
        participation: ParticipationGate | None,
        response_kind: str,
    ) -> FinalDeliveryOutcome:
        """Run the turn's attempt and return how it ended: what it delivered, its pause, its cancellation, or its failure.

        A process shutdown raises, and so does a cancellation of this task, after which the caller still settles the
        turn as cancelled.
        """
        try:
            # The attempt runs against the event the turn already adopted.
            attempt = await self._run_cancellable_response(
                target=target,
                response_function=response_function,
                existing_event_id=existing_event_id(request),
                user_id=request.progress_requester_id,
                show_stop_button=request.contact is None,
            )
        except ResponsePausedForApproval as error:
            if approval_suspension_handler is None:
                raise
            try:
                return await approval_suspension_handler(error)
            except Exception as suspension_error:
                self.deps.logger.exception("approval_suspension_failed", error=str(suspension_error))
                # The span's exit shows the failure unless the pause already committed, which hands the reply to its
                # approval's failure settlement.
                return FinalDeliveryOutcome(
                    ending=Failed(FailureCause.APPROVAL_NOT_STARTED),
                    event_id=existing_event_id(request),
                )
        except Exception as error:
            if current_task_is_process_shutdown():
                raise
            if participation is not None and participation.decline("run_failed_before_decision"):
                # A failure before the participation decision stays quiet.
                self.deps.logger.exception("Response skipped before participation", error=str(error))
                return participation_silence(participation)
            self._log_delivery_failure(response_kind=response_kind, error=error)
            if isinstance(error, PausePresentationError):
                # The run paused, but its reply could not show the pause: no approval exists for it.
                return FinalDeliveryOutcome(ending=Failed(FailureCause.APPROVAL_NOT_STARTED))
            return self._failed_attempt_outcome(error)
        return FinalDeliveryOutcome(ending=attempt) if isinstance(attempt, Cancelled) else attempt

    def _failed_attempt_outcome(self, error: Exception) -> FinalDeliveryOutcome:
        """Classify a delivery or resumed-run exception into a failed outcome with structured ``error_info``."""
        # A stream's failure wraps the error the reader should see.
        shown = error.error if isinstance(error, StreamingDeliveryError) else error
        if isinstance(shown, StructuredReplyError):
            return FinalDeliveryOutcome(
                ending=Failed(FailureCause.ERROR, failure_text(shown), error_info=shown.error_info),
            )
        if not isinstance(shown, Exception):
            return FinalDeliveryOutcome(ending=Failed(FailureCause.ERROR, failure_text(shown)))
        handle = current_span()
        is_approval_resume = handle is not None and handle.span.kind is rl.SpanKind.APPROVAL_RESUME
        model_label, provider = model_error_labels(handle.reply_model if handle is not None else None)
        info = log_reply_error(
            shown,
            self.deps.agent_name,
            runtime_paths=self.deps.runtime_paths,
            model_label=model_label,
            provider=provider,
        )
        detail = info.plain_text if is_approval_resume else failure_text(shown)
        return FinalDeliveryOutcome(ending=Failed(FailureCause.ERROR, detail, error_info=info.to_wire()))

    async def run_and_settle_locked_response(
        self,
        request: ResponseRequest,
        *,
        lifecycle: ResponseLifecycle,
        progress: TurnProgress,
        response_function: Callable[[str | None], Coroutine[Any, Any, FinalDeliveryOutcome]],
        build_post_response_outcome: Callable[[FinalDeliveryOutcome], ResponseOutcome],
        post_response_deps: Callable[[], PostResponseEffectsDeps],
        approval_suspension_handler: Callable[[ResponsePausedForApproval], Awaitable[FinalDeliveryOutcome]]
        | None = None,
        participation: ParticipationGate | None = None,
        reply_session: ReplySession | None = None,
        goal_recorder: TurnRecorder | None = None,
    ) -> FinalDeliveryOutcome:
        """Run generation and settle its terminal lifecycle exactly once: the one place a locked turn's ending is decided.

        The turn's start and its pause or end bracket this run; a turn an approval owns ends when that approval ends.
        ``reply_session`` names the stored session the reply writes; when one of its writes creates that session's
        row, ``session:started`` fires once the attempt settles, before the lifecycle's finalization.
        """
        target = request.response_envelope.target
        cancelled: asyncio.CancelledError | None = None
        resumed = (claimed := current_span()) is not None and claimed.span.kind is rl.SpanKind.APPROVAL_RESUME
        if claimed is not None and goal_recorder is not None:
            claimed.goal_effect = lambda ending: finish_goal_turn(
                request,
                goal_recorder,
                ending,
                follow_up_sources=follow_up_sources(),
            )
        async with (
            self._live_turn(request.turn_id),
            lifecycle.turn(approval_owns_end=partial(self._approval_owns_turn, request)),
        ):
            async with session_started_on_creation(
                reply_session,
                correlation_id=lifecycle.identity.correlation_id,
            ):
                try:
                    await lifecycle.start_turn(resumed=resumed)
                    outcome = await self._attempt_outcome(
                        request,
                        target=target,
                        response_function=response_function,
                        approval_suspension_handler=approval_suspension_handler,
                        participation=participation,
                        response_kind=lifecycle.identity.response_kind,
                    )
                except asyncio.CancelledError as error:
                    if current_task_is_process_shutdown():
                        raise
                    # The turn still settles as cancelled; the cancellation then propagates.
                    cancelled = error
                    outcome = FinalDeliveryOutcome(ending=Cancelled(classify_cancel_source(error)))
            handle = current_span()
            if handle is not None and not handle.exited:
                outcome = await self._end_span_after_outcome(
                    handle,
                    outcome,
                    target=target,
                    delivery_started=progress.delivery_started,
                    contact_turn=request.contact is not None,
                )
            progress.ending = outcome.ending
            await self._finalize_locked_outcome(
                lifecycle,
                outcome,
                post_response_outcome=build_post_response_outcome(outcome),
                post_response_deps=post_response_deps,
            )
            if cancelled is not None:
                raise cancelled
        return outcome

    def queue_fallback_login_notice(self, request: ResponseRequest, outcome: FinalDeliveryOutcome) -> None:
        """After settlement, send a best-effort notice if this foreground user hasn't been notified."""
        notice = outcome.login_fallback
        origin = request.response_envelope.origin
        if (
            notice is None
            or not outcome.delivered_substantive_content
            or request.allows_no_report
            or request.participation is not None
            or not origin.may_answer_interactive_prompt
            or origin.effective_automation_origin is not None
        ):
            return

        async def send() -> None:
            config, paths = self.deps.runtime.config, self.deps.runtime_paths
            requester = canonical_human_requester_id(request.user_id, config, paths)
            if requester is None or disconnected_notice_sent(
                paths.storage_root,
                requester,
                notice.provider,
                notice.connection,
            ):
                return
            label, _ = model_error_labels(model_payload(config, notice.fallback_model))
            async with asyncio.timeout(5):
                event_id = await self.deps.delivery_gateway.send_text(
                    SendTextRequest(
                        request.response_envelope.target,
                        format_fallback_login_notice(
                            notice,
                            fallback_label=label or notice.fallback_model,
                            connections_url=connections_model_accounts_url(paths),
                            fallback_provider=fallback_provider_for_model(
                                config.models.get(notice.fallback_model),
                                runtime_paths=paths,
                            ),
                        ),
                        provenance=UNRESTRICTED_OUTPUT,
                        skip_mentions=True,
                        extra_content={"msgtype": "m.notice"},
                    ),
                )
            # Concurrent first replies can race, but a failed or cancelled send must not suppress the next notice.
            if event_id is not None:
                mark_disconnected_notice_sent(paths.storage_root, requester, notice.provider, notice.connection)

        # Detached from the reply, but the bot still drains this send before closing its Matrix client.
        create_background_task(
            send(),
            name="fallback_login_notice",
            owner=self.deps.runtime,
            context=Context(),
            log_exceptions=False,
        )

    @asynccontextmanager
    async def _live_turn(self, turn_id: str) -> AsyncIterator[None]:
        """Keep the turn's end open for its approval to take while its run is live here."""
        self._turn_ends[turn_id] = None
        try:
            yield
        finally:
            if turn_id in self._turn_ends and self._turn_ends[turn_id] is None:
                del self._turn_ends[turn_id]

    async def _approval_owns_turn(self, request: ResponseRequest, end: TurnEnd) -> bool:
        """Return whether an approval of this turn, paused, resumed, or waited for in place, owns the turn's end.

        A run starts only once no approval owns its source, or resumes the approval that does, so any approval of its
        source is its turn's. The run leaves that approval how it ended, which an error that completed its reply hides
        from the reply's state; an approval that ended while the run was live already took the end.
        """
        continuation = await self.deps.approval_store.approval_continuation_for_source(
            request.response_envelope.source_event_id,
        )
        if request.turn_id not in self._turn_ends:
            return True
        if continuation is not None:
            self._turn_ends[request.turn_id] = end
        return continuation is not None

    async def _end_span_after_outcome(
        self,
        handle: SpanHandle,
        outcome: FinalDeliveryOutcome,
        *,
        target: MessageTarget,
        delivery_started: bool,
        contact_turn: bool,
    ) -> FinalDeliveryOutcome:
        """End a span whose settled outcome wrote no terminal row; return the ending its records committed."""
        gateway = self.deps.delivery_gateway
        match outcome.ending:
            case AwaitingApproval() | Owed():
                # The approval continuation, or the outbox, owns the sources from here.
                await gateway.end_reply_span(handle, handle.with_goal(release_decision(handle), outcome.ending))
                return outcome
            case Completed() | Suppressed():
                # Nothing was answered: a placeholder goes, substantive content stays.
                await gateway.end_reply_span(handle, handle.with_goal(suppress_decision(handle), outcome.ending))
                return outcome
            case Cancelled() | Failed() as ending:
                noted = await gateway.end_interrupted_span(
                    handle,
                    target,
                    ending=ending,
                    delivery_started=delivery_started,
                    contact_turn=contact_turn,
                )
                return outcome if noted is None else noted

    def build_lifecycle(
        self,
        request: ResponseRequest,
        *,
        response_kind: str,
        telemetry: TurnTelemetry | None = None,
        memory_exposures: list[MemoryExposure] | None = None,
    ) -> ResponseLifecycle:
        """Build one request's response lifecycle, with the identity its hooks and delivery carry."""
        if (handle := current_span()) is not None:
            handle.silent_schedule = request.response_envelope.origin.silent_reply_metadata(request.silent_schedule)
        return ResponseLifecycle(
            ResponseLifecycleDeps(
                response_hooks=self.deps.delivery_gateway.deps.response_hooks,
                logger=self.deps.logger,
                process_shutdown_requested=current_task_is_process_shutdown,
            ),
            identity=ResponseIdentity(
                response_kind=response_kind,
                response_envelope=request.response_envelope,
                sources=request.sources,
                correlation_id=correlation_id_for_request(request),
                turn_id=request.turn_id,
                participating_agent_names=request.participating_agent_names or (self.deps.agent_name,),
                contact_turn=request.contact is not None,
                silent_schedule=request.silent_schedule,
                _memory_exposures=[] if memory_exposures is None else memory_exposures,
            ),
            pipeline_timing=request.pipeline_timing,
            telemetry=telemetry,
        )

    async def run_stoppable[T](
        self,
        request: ResponseRequest,
        coroutine: Coroutine[Any, Any, T],
        *,
        delivery_started: bool,
        target: MessageTarget | None = None,
    ) -> T | FinalDeliveryOutcome:
        """Run span-owned non-attempt work in a registered task; on span Stop, end the span and return its outcome."""
        handle = current_span()
        if handle is None:
            return await coroutine
        result = await run_cancellable_span_work(register=handle.register, coroutine=coroutine, logger=self.deps.logger)
        if not isinstance(result, Cancelled):
            return result
        outcome = FinalDeliveryOutcome(ending=result)
        if handle.exited:
            return outcome
        return await self._end_span_after_outcome(
            handle,
            outcome,
            target=target or request.response_envelope.target,
            delivery_started=delivery_started,
            contact_turn=request.contact is not None,
        )

    def start_stop_button(self, request: ResponseRequest, message_id: str | None) -> None:
        """Start showing the Stop button concurrently with preparation and generation."""
        handle = current_span()
        if (
            message_id is None
            or handle is None
            or handle.stop_button_in_flight
            or handle.reply.stop_button_event_id is not None
            or not handle.reply.running
            or request.contact is not None
            or not self.deps.runtime.config.defaults.show_stop_button
        ):
            return
        client = self.client()
        handle.stop_button_in_flight = True

        async def show_stop_button() -> None:
            try:
                await add_stop_button_if_wanted(
                    client=client,
                    logger=self.deps.logger,
                    show_stop_button=True,
                    user_id=request.progress_requester_id,
                    message_id=message_id,
                    add_stop_button=partial(self.deps.delivery_gateway.add_reply_stop_button, handle),
                )
            finally:
                handle.stop_button_in_flight = False

        create_background_task(
            show_stop_button(),
            name=f"stop_button:{handle.span_id}",
            owner=self.deps.runtime,
        )

    async def _run_cancellable_response(
        self,
        *,
        target: MessageTarget,
        response_function: Callable[[str | None], Coroutine[Any, Any, FinalDeliveryOutcome]],
        existing_event_id: str | None,
        user_id: str | None,
        show_stop_button: bool,
    ) -> FinalDeliveryOutcome | Cancelled:
        """Run one response-generation attempt with cancellation support; return what it delivered, or its cancellation."""
        handle = current_span()
        assert handle is not None, "every response attempt runs in a reply span"
        return await ResponseAttemptRunner(
            ResponseAttemptDeps(
                client=self.client(),
                logger=self.deps.logger,
                show_stop_button=lambda: (
                    show_stop_button
                    and not handle.stop_button_in_flight
                    and handle.reply.stop_button_event_id is None
                    and self.deps.runtime.config.defaults.show_stop_button
                ),
            ),
        ).run(
            ResponseAttemptRequest[FinalDeliveryOutcome](
                target=target,
                response_function=response_function,
                existing_event_id=existing_event_id,
                user_id=user_id,
                span=self._span_attempt(handle),
            ),
        )

    def _span_attempt(self, handle: SpanHandle) -> SpanAttempt:
        """Return the current reply span's ownership of an attempt: its Stop and its Stop button."""

        async def reply_event() -> str | None:
            await handle.reply_shown.wait()
            return handle.reply.event_id

        return SpanAttempt(
            register=handle.register,
            add_stop_button=partial(self.deps.delivery_gateway.add_reply_stop_button, handle),
            reply_event=reply_event,
        )
