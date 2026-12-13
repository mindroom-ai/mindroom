"""The approval lifecycle of a response: pause for tool approval, resume the approved run, and recover it."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager, nullcontext
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, assert_never, cast
from uuid import uuid4

from mindroom import interactive
from mindroom import reply_lifecycle as rl
from mindroom.agent_cli.cli_approval_waits import CliApprovalWaits, CliWaiters
from mindroom.ai_policy import entity_ai_policy_scope, with_ai_policy_scope
from mindroom.ai_run_metadata import model_payload, streaming_ai_run_content
from mindroom.approval import manager as approval_manager
from mindroom.approval.continuation_rules import (
    CliExit,
    ContinuationFacts,
    DiscardUnavailable,
    Dispatch,
    Fence,
    Finish,
    OwnerUnavailable,
    Release,
    Resume,
    Resumed,
    Settle,
    Step,
    Wait,
    WakeSources,
    continuation_facts,
    next_step,
)
from mindroom.approval.execution import AgentApprovalExecution, continuation_model, note_reply_model
from mindroom.approval.failure import (
    cancelled_failure,
    prepare_approval_failure,
    read_final,
)
from mindroom.approval.receipt_readers import approval_receipt_context
from mindroom.approval.response import (
    ApprovalPausePlan,
    continuation_response_kind,
    continuation_target,
    identify_approval_tools,
    plan_approval_calls,
    publish_generation,
    require_ordered_pause_presentation,
)
from mindroom.attachments.storage import load_attachment, parent_attachment_refs_in_history
from mindroom.authorization import is_sender_allowed_for_entity_replies_in_room
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.cancellation import classify_cancel_source, current_task_is_process_shutdown
from mindroom.contacts.turns import contact_admission
from mindroom.delegation.recovery import cancel_approval_delegations
from mindroom.delivery_gateway import (
    EditTextRequest,
    FinalDeliveryRequest,
    ResponseRunLink,
    SendTextRequest,
)
from mindroom.error_handling import StructuredReplyError, describe_reply_error, model_error_labels
from mindroom.event_journal.approval_continuations import (
    ApprovalAdvance,
    ApprovalContinuation,
    ApprovalFailure,
    ApprovalMemoryTurn,
)
from mindroom.event_journal.outbox import RUN_SUCCEEDED_RESULT_KEY
from mindroom.final_delivery import (
    AwaitingApproval,
    Cancelled,
    Completed,
    Failed,
    FailureCause,
    FinalDeliveryOutcome,
    Owed,
    Suppressed,
    TurnEnd,
    TurnEnding,
    TurnProgress,
    approval_failure,
    model_call_limit_notice,
)
from mindroom.history.session_context import create_scope_session_storage, resolve_bound_team_scope
from mindroom.history.turn_recorder import TurnRecorder
from mindroom.history.types import HistoryScope
from mindroom.hooks.context import MessageEnvelope
from mindroom.hooks.types import (
    EVENT_MESSAGE_AFTER_RESPONSE,
    EVENT_MESSAGE_CANCELLED,
    EVENT_TURN_ENDED,
    TurnOutcome,
)
from mindroom.interactive import InteractiveMetadata
from mindroom.llm.runs import RunRecord, TeamRunRecord
from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
from mindroom.matrix.guarded_rooms import guarded_room
from mindroom.matrix.presence import should_use_streaming
from mindroom.matrix.provenance import TurnOutput
from mindroom.matrix.thread_forks import fork_parent_scopes
from mindroom.matrix_content_keys import (
    COMPACTIONS_CONTENT_KEY,
    RESOLVED_IN_TURN_KEY,
    STREAM_STATUS_APPROVAL_PENDING,
    STREAM_STATUS_KEY,
    STREAM_STATUS_PENDING,
)
from mindroom.memory.contracts import MemoryExposure, MemoryPolicyError
from mindroom.post_response_effects import ResponseOutcome, apply_post_response_effects
from mindroom.reply_lifecycle import ApprovalFailureKind, NoteKind
from mindroom.reply_presentation import (
    AGENT_PLACEHOLDER,
    TEAM_PLACEHOLDER,
    Presentation,
    current_answer,
    decode_presentation,
    encode_presentation,
    note_segment,
    render_body,
    with_display_body,
)
from mindroom.reply_scope import (
    ReplyWriteRefusedError,
    SpanHandle,
    SpanSlot,
    current_span,
    initial_write,
    pause_decision,
    pause_write,
)
from mindroom.reply_turn.enrichment import with_silent_schedule_delivery
from mindroom.reply_turn.request import (
    ResponseRequest,
    correlation_id_for_request,
    merge_response_extra_content,
    reply_authorization_entity_names,
    response_typing_indicator,
)
from mindroom.response_turn import CompletedApprovalRun, PausedAnswer, PausedAttempt
from mindroom.run_telemetry import TurnTelemetry, project_run_telemetry
from mindroom.session_storage.lanes import run_session_storage_operation
from mindroom.teams.resume import continue_paused_team_run, hydrate_team_member_runs
from mindroom.teams.spec import TeamMode
from mindroom.tool_system.events import body_without_tool_markers
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.usage.turn_storage import prior_approval_provider_calls

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence
    from contextlib import AbstractAsyncContextManager

    from mindroom.active_runs import ActiveRunPublisher
    from mindroom.config.main import Config
    from mindroom.delivery_gateway import ResponseIdentity
    from mindroom.event_journal.approval_signals import EndedApproval
    from mindroom.event_journal.models import MatrixDelivery
    from mindroom.llm.runs import AnyRunRecord, RunRequirement
    from mindroom.memory_reply_binding import MemoryReplyBinding
    from mindroom.message_target import MessageTarget
    from mindroom.post_response_effects import PostResponseEffectsDeps
    from mindroom.reply_turn.locked_turn import LockedTurns, ReplyTurnDeps
    from mindroom.reply_turn.request import PreparedResponseRuntime
    from mindroom.response_lifecycle import ResponseLifecycleCoordinator
    from mindroom.run_telemetry import RunTelemetry
    from mindroom.session_storage.store import ConversationStore
    from mindroom.streaming import ProgressPublisher, ProgressStream
    from mindroom.tool_system.events import ToolTraceEntry
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["ApprovalContinuationRunner"]

# The note a settled failure shows below its reply; an error's carries its reason.
_FAILURE_NOTES = {
    ApprovalFailureKind.USER_STOP: NoteKind.CANCELLED,
    ApprovalFailureKind.RESTART: NoteKind.RESTART,
    ApprovalFailureKind.INTERRUPTED: NoteKind.INTERRUPTED,
}


def _error(detail: str) -> ApprovalFailure:
    return ApprovalFailure(ApprovalFailureKind.ERROR, detail)


_UNAUTHORIZED = _error("Current authorization no longer permits this tool approval continuation.")


def _ending_of_span(span: rl.Span) -> TurnEnding:
    """Return how the turn a frozen approval FINAL answered ended, from the span that wrote it.

    A FINAL that is not the resume's answer is the note its failure, or a Stop, ended the reply with.
    """
    if span.outcome is rl.SpanOutcome.COMPLETED:
        return Completed()
    return Cancelled("user_stop") if span.outcome is rl.SpanOutcome.CANCELLED else Failed(FailureCause.ERROR)


def _exposure_pairs(exposures: Iterable[MemoryExposure]) -> tuple[tuple[str, str], ...]:
    return tuple((item.backend, item.token) for item in exposures)


def _restore_exposures(continuation: ApprovalContinuation) -> list[MemoryExposure]:
    return [MemoryExposure(backend, token) for backend, token in continuation.memory_exposures]


@dataclass(slots=True)
class _ResumeMemory:
    """The same resumed tool context drives both the pre-FINAL checkpoint and the live write."""

    context: ToolRuntimeContext | None = None

    def capture(self, context: ToolRuntimeContext) -> None:
        self.context = context


def _approval_memory_scope(
    continuation: ApprovalContinuation,
    config: Config,
) -> tuple[str | list[str], str | None] | None:
    if continuation.entity_kind == "agent":
        return continuation.entity_name, None
    if continuation.entity_name not in config.teams:
        return None
    return list(continuation.team_member_names), continuation.entity_name


def _paused_answer(buffered: str | None = None) -> PausedAnswer:
    """Return the answer the current approval resume continues, as its reply's records keep it."""
    handle = current_span()
    assert handle is not None, "every approval resume runs in its reply's resume span"
    segment = (
        current_answer(handle.base, handle.span_id)
        if buffered is None
        else current_answer(decode_presentation(buffered), None)
    )
    if segment is None:
        return PausedAnswer()
    # The resume completes these entries in place; the span's base keeps what the pause showed.
    return PausedAnswer(text=segment.text, tool_trace=deepcopy(segment.tool_trace), team_state=segment.team_state)


@dataclass(frozen=True)
class _PauseDisplay:
    """The resumable answer and the safe body and trace its pause actually shows."""

    canonical: Presentation
    body: str
    trace: tuple[ToolTraceEntry, ...]
    frozen_display: Presentation | None


def _pause_display(handle: SpanHandle, paused: PausedAttempt, *, waiting_text: str | None) -> _PauseDisplay:
    """Render the whole pause once, preserving an acknowledged wire body verbatim."""
    # The resume restores this trace even when the pause's Matrix payload hides tools.
    shown = handle.presentation(
        paused.response_text or "",
        tuple(paused.tool_trace),
        team_state=paused.response_presentation_state or None,
        trailing_note=None if waiting_text is None else note_segment(NoteKind.APPROVAL_WAIT, waiting_text),
    )
    raw_body, trace = render_body(shown)
    body = paused.acknowledged_response_text
    if body is None:
        text = "" if raw_body == shown.placeholder else raw_body
        formatted = interactive.parse_and_format_interactive(text, warn_unparsed=False).formatted_text
        body = interactive.hide_unfinished_interactive(formatted) or waiting_text or AGENT_PLACEHOLDER
    return _PauseDisplay(
        canonical=shown,
        body=body,
        trace=trace if shown.show_tool_calls else (),
        frozen_display=None if body == raw_body else with_display_body(shown, body, trace),
    )


@dataclass(frozen=True)
class _ApprovalPausePresentation:
    """Visible response state published for one chained approval generation."""

    response_text: str
    tool_trace: tuple[ToolTraceEntry, ...]
    approval_pending: bool


def _advanced_pause_outcome(
    current: ApprovalContinuation,
    presentation: _ApprovalPausePresentation,
) -> FinalDeliveryOutcome:
    if current.memory_reply_binding is not None:
        return FinalDeliveryOutcome(ending=AwaitingApproval())
    return FinalDeliveryOutcome(
        ending=AwaitingApproval(),
        event_id=current.response_event_id,
        is_visible_response=True,
        final_visible_body=presentation.response_text,
        delivery_kind="edited",
        tool_trace=presentation.tool_trace,
        extra_content={
            STREAM_STATUS_KEY: STREAM_STATUS_APPROVAL_PENDING
            if presentation.approval_pending
            else STREAM_STATUS_PENDING,
        },
    )


@dataclass(frozen=True)
class _ShownPause:
    """Where a pause shows before its continuation exists."""

    response_event_id: str | None
    delivery_kind: Literal["sent", "edited"] | None
    handle: SpanHandle
    display: _PauseDisplay

    @property
    def edit_required(self) -> bool:
        """Whether the pause still needs a row to update the reply."""
        return self.delivery_kind == "edited"


# How a paused reply's state, once its approval ended, ends its turn; one released to replay is not ended.
_TURN_OUTCOMES: dict[rl.ReplyState | None, TurnOutcome] = {
    rl.ReplyState.COMPLETED: TurnOutcome.COMPLETED,
    rl.ReplyState.CANCELLED: TurnOutcome.CANCELLED,
    rl.ReplyState.GONE: TurnOutcome.CANCELLED,
    rl.ReplyState.FAILED: TurnOutcome.FAILED,
}


def _read_continuation_run(continuation: ApprovalContinuation, store: ConversationStore) -> AnyRunRecord | None:
    """Load the exact run in its session; rehydrate persisted team member rows for aggregate telemetry."""
    record = store.get_run(continuation.run_id)
    if record is None or record.session_id != continuation.session_id or record.parent_run_id is not None:
        return None
    if isinstance(record, TeamRunRecord) and continuation.entity_kind == "team":
        return hydrate_team_member_runs(record, store.list_runs(continuation.session_id))[0]
    return record if isinstance(record, RunRecord) and continuation.entity_kind == "agent" else None


@dataclass
class ApprovalContinuationRunner:
    """Pause a response for tool approval, resume its approved run, and recover it after a failure or restart.

    It settles through the locked turns it shares with the response runner, which hands it paused turns; it knows
    nothing of that runner.
    """

    locked: LockedTurns = field(repr=False)
    lifecycle_coordinator: ResponseLifecycleCoordinator = field(repr=False)
    # Which sources a response waits on in place for a minimal-mode decision.
    cli_waiters: CliWaiters = field(repr=False)
    active_runs: ActiveRunPublisher | None = field(default=None, repr=False)
    _approval_execution: AgentApprovalExecution = field(init=False, repr=False)
    _cli_approval_waits: CliApprovalWaits = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Bind response-side approval collaborators to the event journal."""
        self._cli_approval_waits = CliApprovalWaits(
            store=self.deps.approval_store,
            claim=self._claim_in_place_approval,
            advance=self._advance_in_place_approval,
            exit=self._cli_exit,
            waiters=self.cli_waiters,
        )
        self._approval_execution = AgentApprovalExecution(
            config=lambda: self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
            knowledge_access=self.deps.knowledge_access,
            refresh_scheduler=self.locked.knowledge_refresh_scheduler,
        )

    @property
    def deps(self) -> ReplyTurnDeps:
        """Return the collaborators every owner of a reply turn shares."""
        return self.locked.deps

    async def _failed_approval_handoff(
        self,
        approval_id: str,
        *,
        error: BaseException,
    ) -> FinalDeliveryOutcome | None:
        """Return suspension ownership only after failure intent is durable."""
        detail = (
            "Tool approval suspension was cancelled."
            if isinstance(error, asyncio.CancelledError)
            else str(error) or "Tool approval suspension failed."
        )
        # Fence the continuation the suspension created, whose card publication did not finish.
        born = await self.deps.approval_store.approval_continuation(approval_id)
        continuation = None if born is None else await self._request_failure(born, _error(detail))
        if continuation is None:
            return None
        return FinalDeliveryOutcome(
            ending=AwaitingApproval(),
            event_id=continuation.response_event_id,
            is_visible_response=True,
            extra_content={STREAM_STATUS_KEY: STREAM_STATUS_APPROVAL_PENDING},
        )

    async def suspend_for_approval(  # noqa: C901, PLR0911, PLR0912
        self,
        paused: PausedAttempt,
        *,
        request: ResponseRequest,
        target: MessageTarget,
        execution_identity: ToolExecutionIdentity,
        entity_kind: Literal["agent", "team"],
        history_scope: HistoryScope,
        show_tool_calls: bool,
        team_member_names: tuple[str, ...] = (),
        team_mode: str | None = None,
        budget_fallback_from: str | None = None,
        routing_metadata: dict[str, object] | None = None,
        memory_reply_binding: MemoryReplyBinding | None = None,
        memory_exposures: Sequence[MemoryExposure] | None = None,
    ) -> FinalDeliveryOutcome:
        """Persist a paused run, expose its cards, and leave the response lock."""
        requester_id = request.user_id or execution_identity.requester_id
        if requester_id is None:
            msg = "Approval continuation requires the original requester identity"
            raise RuntimeError(msg)
        current = await self.deps.approval_store.approval_continuation_for_source(
            request.response_envelope.source_event_id,
        )
        if current is not None:
            if (
                current.state == "claimed"
                and (handle := current_span()) is not None
                and current.claim_span_id == handle.span_id
            ):
                presentation = await self._advance_pause(
                    current,
                    paused,
                    target=target,
                    in_place=False,
                    memory_exposures=memory_exposures,
                )
                return _advanced_pause_outcome(current, presentation)
            if (
                paused.cli_call is not None
                and current.state in {"waiting", "ready"}
                and current.run_id == paused.run_id
                and current.session_id == paused.session_id
                and current.cli_call == paused.cli_call
            ):
                await self._end_expired_in_place_wait()
                if current.memory_reply_binding is not None:
                    return FinalDeliveryOutcome(ending=AwaitingApproval())
                return FinalDeliveryOutcome(
                    ending=AwaitingApproval(),
                    event_id=current.response_event_id,
                    is_visible_response=True,
                    tool_trace=tuple(paused.tool_trace) if show_tool_calls else (),
                )
        if memory_reply_binding is None:
            require_ordered_pause_presentation(paused, show_tool_calls=show_tool_calls)
        elif memory_exposures is None:
            raise MemoryPolicyError
        identified_tools = identify_approval_tools(
            paused,
            default_agent_name=self.deps.agent_name,
        )
        approval_id = uuid4().hex
        try:
            plan = await plan_approval_calls(
                identified_tools,
                config=self.deps.runtime.config,
                runtime_paths=self.deps.runtime_paths,
                requester_id=requester_id,
                toolkit_owners=paused.toolkit_owners,
                room_id=target.room_id,
                thread_id=target.resolved_thread_id,
            )
            approval_pending = plan.waiting_text is not None
            stream_status = STREAM_STATUS_APPROVAL_PENDING if approval_pending else STREAM_STATUS_PENDING
            buffered = None
            if memory_reply_binding is not None:
                if approval_pending:
                    return FinalDeliveryOutcome(ending=Failed(FailureCause.ERROR))
                handle = current_span()
                assert handle is not None
                buffered = encode_presentation(_pause_display(handle, paused, waiting_text=None).canonical)
                shown = _ShownPause(handle.reply.event_id, None, handle, _PauseDisplay(handle.base, "", (), None))
            else:
                shown = await self._show_pause(
                    paused,
                    waiting_text=plan.waiting_text,
                    target=target,
                    stream_status=stream_status,
                )
            response_event_id = shown.response_event_id
            if response_event_id is None and memory_reply_binding is None:
                msg = "Could not publish the suspended approval response"
                raise RuntimeError(msg)  # noqa: TRY301

            continuation_state: Literal["waiting", "ready"] = (
                "ready" if all(call.decision is not None for call in plan.calls) else "waiting"
            )
            draft = ApprovalContinuation(
                approval_id=approval_id,
                cli_call=deepcopy(paused.cli_call),
                run_id=paused.run_id,
                session_id=paused.session_id,
                entity_kind=entity_kind,
                entity_name=self.deps.agent_name,
                room_id=target.room_id,
                thread_id=target.resolved_thread_id,
                requester_id=requester_id,
                response_event_id=response_event_id,
                sources=request.sources,
                final_delivery_id=shown.handle.span.delivery_id,
                calls=plan.calls,
                state=continuation_state,
                delegation_storage_bindings=paused.delegation_storage_bindings,
                show_tool_calls=show_tool_calls,
                execution_identity=execution_identity,
                runtime_model_name=paused.runtime_model_name,
                budget_fallback_from=budget_fallback_from,
                routing_metadata=routing_metadata,
                continuation_count=paused.continuation_count,
                team_member_names=team_member_names,
                team_member_model_names=paused.team_member_model_names,
                team_mode=team_mode,
                request_body=request.response_envelope.body,
                attachment_ids=tuple(request.attachment_ids or ()),
                runtime_attachment_ids=paused.runtime_attachment_ids,
                memory_exposures=_exposure_pairs(
                    paused.memory_exposures if memory_exposures is None else memory_exposures,
                ),
                memory_reply_binding=memory_reply_binding,
                buffered_presentation=buffered,
                mentioned_agents=request.response_envelope.mentioned_agents,
                hook_source=request.response_envelope.hook_source,
                message_received_depth=request.response_envelope.message_received_depth,
                dispatch_policy_source_kind=request.response_envelope.dispatch_policy_source_kind,
                correlation_id=correlation_id_for_request(request),
                reply_to_event_id=target.reply_to_event_id,
                turn_id=request.turn_id,
                history_scope=history_scope,
                scheduled_history_budget=request.scheduled_history_budget,
                silent_schedule=request.silent_schedule,
                origin=request.response_envelope.origin,
                participation_turn=request.participation is not None,
                memory_prompt=request.prompt,
                memory_thread_history=tuple(
                    ApprovalMemoryTurn(
                        sender=message.sender,
                        body=body_without_tool_markers(message.body, message.content),
                    )
                    for message in request.thread_history
                ),
                thread_summary_message_count_hint=self.locked.thread_summary_message_count_hint(request),
                runtime_generation=(self.deps.approval_runtime_generation if continuation_state == "waiting" else None),
            )
            # Later messages of the conversation wait while the approval is pending, as behind a running reply:
            # the pause's commit holds the conversation while this reply still holds its lock.
            paused_now = await self._pause_reply(
                shown.handle,
                draft,
                display=shown.display,
                edit_event_id=response_event_id if shown.edit_required else None,
                # A response-local CLI wait keeps its span running while it waits.
                in_place=paused.cli_call is not None,
                target=target,
                stream_status=stream_status,
            )
            continuation = await self.deps.approval_store.approval_continuation(approval_id)
            if (
                continuation is None
                or continuation.state != continuation_state
                or (not paused_now and not shown.edit_required)
            ):
                msg = "Approval continuation lost its journal source ownership"
                raise RuntimeError(msg)  # noqa: TRY301

            await self._publish_generation(
                continuation,
                plan,
                target=target,
                failure_reason="Approval card creation failed",
            )
            if memory_reply_binding is not None:
                return FinalDeliveryOutcome(ending=AwaitingApproval())
            return FinalDeliveryOutcome(
                ending=AwaitingApproval(),
                event_id=response_event_id,
                is_visible_response=True,
                final_visible_body=shown.display.body if shown.delivery_kind is not None else None,
                delivery_kind=shown.delivery_kind,
                tool_trace=shown.display.trace,
                extra_content={STREAM_STATUS_KEY: stream_status},
            )
        except (asyncio.CancelledError, Exception) as error:
            handoff = await self._failed_approval_handoff(
                approval_id,
                error=error,
            )
            if handoff is not None:
                return handoff
            raise

    def _pause_extra_content(
        self,
        stream_status: str,
        *,
        runtime_model_name: str | None,
        handle: SpanHandle,
    ) -> dict[str, Any]:
        """Build pause write metadata with stream status, provisional run progress, and compaction entries."""
        extra_content: dict[str, Any] = {STREAM_STATUS_KEY: stream_status}
        if runtime_model_name is not None:
            model = model_payload(self.deps.runtime.config, runtime_model_name)
            handle.reply_model = model
            # Keep the answering/fallback model and live metrics already recorded by the run; only seed the
            # configured runtime model when no provisional metrics have been recorded yet.
            if not handle.ai_run_progress.has_metrics():
                handle.ai_run_progress.set_model(model)
        extra_content.update(handle.ai_run_progress.content(fallback_model=handle.reply_model))
        if (compactions := handle.compactions.content()) is not None:
            extra_content[COMPACTIONS_CONTENT_KEY] = compactions
        return extra_content

    async def _show_pause(
        self,
        paused: PausedAttempt,
        *,
        waiting_text: str | None,
        target: MessageTarget,
        stream_status: str,
    ) -> _ShownPause:
        """Show a pause before its continuation exists, or prepare the reply row that shows it."""
        handle = current_span()
        assert handle is not None, "a pause runs in its reply's span"
        shows_text = waiting_text is not None or bool(paused.response_text)
        # The reply's records show the pause; its row is written with the continuation.
        display = _pause_display(handle, paused, waiting_text=waiting_text)
        reply = await handle.runtime.store.replies.load(handle.reply_id)
        assert reply is not None, "a span's reply exists while it pauses"
        if reply.event_id is None:
            # The pause is the reply's first visible message, so its create shows it.
            created = await self.deps.delivery_gateway.send_text(
                SendTextRequest(
                    provenance=TurnOutput(handle.base.turn_restrictions),
                    target=target,
                    response_text=display.body,
                    extra_content=self._pause_extra_content(
                        stream_status,
                        runtime_model_name=paused.runtime_model_name,
                        handle=handle,
                    ),
                    tool_trace=list(display.trace) or None,
                    reply_write=initial_write(
                        handle,
                        display.frozen_display or display.canonical,
                        placeholder_only=False,
                    ),
                ),
            )
            return _ShownPause(created, "sent", handle, display)
        if not shows_text:
            return _ShownPause(reply.event_id, None, handle, display)
        return _ShownPause(reply.event_id, "edited", handle, display)

    async def _advance_reply_pause(
        self,
        handle: SpanHandle,
        target: MessageTarget,
        advance: ApprovalAdvance,
        *,
        display: _PauseDisplay,
        stream_status: str,
        in_place: bool,
    ) -> tuple[ApprovalContinuation | None, bool]:
        """Advance the continuation and pause the span's reply with the pause row, in one transaction.

        Returns the advanced continuation and whether its pause row reached Matrix.
        """
        edit_event_id = None
        if advance.buffered_presentation is not None:
            display = replace(display, canonical=handle.base)
        else:
            reply = await handle.runtime.store.replies.load(handle.reply_id)
            assert reply is not None
            assert reply.event_id is not None, "an ordinary resume shows its paused event"
            edit_event_id = reply.event_id
        try:
            shown = await self._pause_reply(
                handle,
                advance,
                target=target,
                edit_event_id=edit_event_id,
                display=display,
                in_place=in_place,
                stream_status=stream_status,
            )
        except ReplyWriteRefusedError:
            # A Stop committed while the pause was prepared; neither was written.
            return None, False
        current = await self.deps.approval_store.approval_continuation(advance.approval_id)
        if current is None or current.generation != advance.claimant_generation + 1:
            return None, False
        # The pause row committed with the advance: recovery sends it if this send
        # did not land, and only a permanent refusal fails the approval.
        return current, shown or current.state == "waiting"

    async def _claim_in_place_approval(
        self,
        current: ApprovalContinuation,
    ) -> ApprovalContinuation | None:
        """Claim a ready continuation for the response waiting on it, resuming its reply in place."""
        handle = current_span()
        assert handle is not None, "a response-local wait runs in its reply's span"
        claimed, applied = await self.deps.approval_store.claim_approval_in_place(
            current.approval_id,
            runtime_generation=self.deps.approval_runtime_generation,
            reply_id=handle.reply_id,
            span_id=handle.span_id,
        )
        if applied is not None:
            await handle.runtime.committed(applied, handle)
        return claimed

    async def _advance_in_place_approval(
        self,
        current: ApprovalContinuation,
        paused: PausedAttempt,
        target: MessageTarget,
    ) -> None:
        """Record the next pause of a run that waits in place, with its reply's pause row."""
        await self._advance_pause(
            current,
            paused,
            target=target,
            in_place=True,
            memory_exposures=paused.memory_exposures if current.memory_reply_binding is not None else None,
        )

    async def _end_expired_in_place_wait(self) -> None:
        """End the span of a response-local wait that expired; the reply waits for the decision."""
        handle = current_span()
        assert handle is not None, "a response-local wait runs in its reply's span"
        if handle.exited:
            return
        reply = await handle.runtime.store.replies.load(handle.reply_id)
        assert reply is not None
        handle.note_reply(reply)
        shown = decode_presentation(reply.presentation).with_turn_restrictions(handle.base.turn_restrictions)
        if (ai_run := handle.ai_run_progress.payload(fallback_model=handle.reply_model)) is not None:
            shown = replace(shown, ai_run=ai_run)
        await self.deps.delivery_gateway.end_reply_span(
            handle,
            pause_decision(
                handle,
                shown,
                in_place=False,
                stage=None,
            ),
        )

    async def _pause_reply(
        self,
        handle: SpanHandle,
        hold: ApprovalContinuation | ApprovalAdvance,
        *,
        display: _PauseDisplay,
        edit_event_id: str | None,
        in_place: bool,
        target: MessageTarget,
        stream_status: str,
    ) -> bool:
        """Record the pause with its continuation, editing only when there is a new public display."""
        if edit_event_id is None:
            return await self.deps.delivery_gateway.pause_shown_reply(
                handle,
                pause_decision(handle, display.canonical, in_place=in_place, stage=None),
                enqueue=partial(self.deps.approval_store.pause_for_approval, hold),
            )
        return await self._edit_pause_row(
            handle,
            hold,
            target=target,
            event_id=edit_event_id,
            display=display,
            in_place=in_place,
            stream_status=stream_status,
        )

    async def _edit_pause_row(
        self,
        handle: SpanHandle,
        hold: ApprovalContinuation | ApprovalAdvance,
        *,
        target: MessageTarget,
        event_id: str,
        display: _PauseDisplay,
        in_place: bool,
        stream_status: str,
    ) -> bool:
        """Edit the paused reply with its pause row, recorded with the continuation ``hold`` creates or advances.

        A rule that refuses the pause (a Stop committed while it was prepared) raises ``ReplyWriteRefusedError``.
        """
        extra_content = self._pause_extra_content(
            stream_status,
            runtime_model_name=hold.runtime_model_name,
            handle=handle,
        )
        shown = handle.with_live_ai_run(display.canonical)
        frozen_display = None if display.frozen_display is None else handle.with_live_ai_run(display.frozen_display)
        return await self.deps.delivery_gateway.edit_text(
            EditTextRequest(
                provenance=TurnOutput(handle.base.turn_restrictions),
                target=target,
                event_id=event_id,
                new_text=display.body,
                extra_content=extra_content,
                tool_trace=list(display.trace) or None,
                reply_write=pause_write(
                    handle,
                    shown,
                    in_place=in_place,
                    enqueue=partial(self.deps.approval_store.pause_for_approval, hold),
                    frozen_display=frozen_display,
                ),
            ),
        )

    async def _publish_generation(
        self,
        continuation: ApprovalContinuation,
        plan: ApprovalPausePlan,
        *,
        target: MessageTarget,
        failure_reason: str,
    ) -> None:
        """Publish a paused generation's cards, release its lease, and wake it when it is executable."""
        await publish_generation(
            continuation,
            plan,
            config=self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
            store=self.deps.approval_store,
            target=target,
            failure_reason=failure_reason,
            retry_sources=self.deps.retry_approval_sources,
        )

    async def _advance_pause(
        self,
        current: ApprovalContinuation,
        paused: PausedAttempt,
        *,
        target: MessageTarget,
        in_place: bool = False,
        memory_exposures: Sequence[MemoryExposure] | None = None,
    ) -> _ApprovalPausePresentation:
        """Replace one claim with the run's next exact pause generation, recorded with the reply's pause row."""
        protected = current.memory_reply_binding is not None
        if current.invalid_memory_reply or (protected and memory_exposures is None):
            raise MemoryPolicyError
        if not protected:
            require_ordered_pause_presentation(paused, show_tool_calls=current.show_tool_calls)
        identified = identify_approval_tools(paused, default_agent_name=current.entity_name)
        plan = await plan_approval_calls(
            identified,
            config=self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
            requester_id=current.requester_id,
            toolkit_owners=paused.toolkit_owners,
            room_id=target.room_id,
            thread_id=target.resolved_thread_id,
        )
        approval_pending = plan.waiting_text is not None
        if protected and approval_pending:
            raise MemoryPolicyError
        handle = current_span()
        assert handle is not None, "a chained pause runs in its reply's span"
        display = _pause_display(handle, paused, waiting_text=plan.waiting_text)
        stream_status = STREAM_STATUS_APPROVAL_PENDING if approval_pending else STREAM_STATUS_PENDING
        advance = ApprovalAdvance(
            approval_id=current.approval_id,
            claimant_generation=current.generation,
            run_id=paused.run_id,
            session_id=paused.session_id,
            calls=plan.calls,
            runtime_model_name=paused.runtime_model_name,
            continuation_count=max(current.continuation_count, paused.continuation_count),
            delegation_storage_bindings=paused.delegation_storage_bindings,
            cli_call=paused.cli_call,
            runtime_attachment_ids=paused.runtime_attachment_ids,
            memory_exposures=_exposure_pairs(paused.memory_exposures if memory_exposures is None else memory_exposures),
            buffered_presentation=encode_presentation(display.canonical) if protected else None,
        )
        publishing, shown_with_pause = await self._advance_reply_pause(
            handle,
            target,
            advance,
            display=display,
            stream_status=stream_status,
            in_place=in_place,
        )
        if publishing is None:
            msg = "Could not persist the chained approval pause"
            raise RuntimeError(msg)
        failure_reason = "Chained approval publication failed"
        try:
            if not shown_with_pause:
                raise RuntimeError(failure_reason)  # noqa: TRY301
            await self._publish_generation(
                publishing,
                plan,
                target=target,
                failure_reason=failure_reason,
            )
        except (asyncio.CancelledError, Exception):
            await self._request_failure(publishing, _error(failure_reason))
            raise
        return _ApprovalPausePresentation(
            response_text=display.body,
            tool_trace=display.trace,
            approval_pending=approval_pending,
        )

    @asynccontextmanager
    async def cli_approval_scope(
        self,
        runtime: PreparedResponseRuntime,
        *,
        request: ResponseRequest,
        progress: TurnProgress,
        history_scope: HistoryScope,
    ) -> AsyncIterator[PreparedResponseRuntime]:
        """Attach approval publication to this response's real source and placeholder."""
        async with self._cli_approval_handler_scope(
            request=request,
            progress=progress,
            history_scope=history_scope,
            target=runtime.tool_context.target,
            show_tool_calls=runtime.show_tool_calls,
            settle_terminal=True,
            tool_context=runtime.tool_context,
            budget_fallback_from=runtime.budget_fallback_from,
            routing_metadata=runtime.routing_metadata,
        ) as handler:
            yield replace(runtime, tool_context=replace(runtime.tool_context, cli_approval_handler=handler))

    def _cli_approval_handler_scope(
        self,
        *,
        request: ResponseRequest,
        progress: TurnProgress,
        history_scope: HistoryScope,
        target: MessageTarget,
        tool_context: ToolRuntimeContext,
        show_tool_calls: bool,
        settle_terminal: bool,
        budget_fallback_from: str | None,
        routing_metadata: dict[str, object] | None,
    ) -> AbstractAsyncContextManager[Callable[[PausedAttempt], Awaitable[tuple[RunRequirement, ...]]]]:
        """Bind this request's approval publication and authorization to its CLI wait scope."""
        return self._cli_approval_waits.scope(
            source_event_ids=request.sources.pending_event_ids,
            progress=progress,
            target=target,
            publish=partial(
                self.suspend_for_approval,
                request=request,
                target=target,
                execution_identity=tool_context.execution_identity,
                entity_kind="agent",
                budget_fallback_from=budget_fallback_from,
                routing_metadata=routing_metadata,
                history_scope=history_scope,
                show_tool_calls=show_tool_calls,
                memory_reply_binding=tool_context._memory_reply_binding,
                memory_exposures=tool_context._memory_exposures
                if tool_context._memory_reply_binding is not None
                else None,
            ),
            authorize=lambda: self.locked.request_remains_authorized(request),
            settle_terminal=settle_terminal,
        )

    async def checkpoint_final_exposures(
        self,
        approval_id: str,
        claim_span_id: str | None,
        identity: ResponseIdentity,
        tool_context: ToolRuntimeContext | None,
    ) -> ApprovalContinuation | None:
        """Keep post-pause reads and the intended destination for FINAL recovery, or yield to the new owner."""
        # An in-place CLI wait can advance the generation within the same span. Only that span can
        # checkpoint the latest pause, and the write fences its generation again before delivery.
        current = await self.deps.approval_store.approval_continuation(approval_id)
        if current is None or current.state != "claimed" or current.claim_span_id != claim_span_id:
            return None
        if current.invalid_memory_reply or current.memory_reply_binding != identity._memory_reply_binding:
            raise MemoryPolicyError
        exposures = _exposure_pairs(identity._memory_exposures)
        destination = None
        if tool_context is not None and (scope := _approval_memory_scope(current, tool_context.config)) is not None:
            agent_name, team_name = scope
            destination = self.locked.conversation_memory_destination(
                agent_name=agent_name,
                team_name=team_name,
                config=tool_context.config,
                plugins=tool_context.plugins,
                hook_source=current.hook_source,
                origin=current.origin,
            )
        # Even with no new reads, recovery must distinguish a deliberate no-write from a legacy FINAL.
        destination = destination or "none"
        if not await self.deps.approval_store.checkpoint_memory_exposures(current, exposures, destination):
            return None
        return replace(current, memory_exposures=exposures, memory_destination=destination)

    async def _execute_claimed_approval(
        self,
        claimed: ApprovalContinuation,
        *,
        request: ResponseRequest,
        target: MessageTarget,
        identity: ResponseIdentity,
        resume_memory: _ResumeMemory | None = None,
        recorder: TurnRecorder | None = None,
    ) -> tuple[FinalDeliveryOutcome, ApprovalContinuation]:
        """Deliver execution output against the latest native continuation generation."""
        if claimed.invalid_memory_reply or (
            claimed.memory_reply_binding is not None
            and claimed.memory_reply_binding.sender_id != self.deps.matrix_full_id
        ):
            raise MemoryPolicyError
        resume_memory = resume_memory or _ResumeMemory()
        tool_trace: list[ToolTraceEntry] = []
        provisional_ai_run: dict[str, Any] | None = None
        if claimed.runtime_model_name is not None:
            model = model_payload(self.deps.runtime.config, claimed.runtime_model_name)
            provisional_ai_run = streaming_ai_run_content(model)
            if (handle := current_span()) is not None:
                handle.set_reply_model(model)
        # Streaming requesters watch the resumed work in the reply it continues, unless the turn is quiet.
        # Progress closes before any terminal edit, which stays owned below.
        progress_scope: AbstractAsyncContextManager[ProgressStream | None] = (
            self.deps.delivery_gateway.stream_progress(
                target=target,
                event_id=claimed.response_event_id,
                identity=identity,
                show_tool_calls=claimed.show_tool_calls,
                extra_content=merge_response_extra_content(provisional_ai_run, claimed.attachment_ids),
                visible_progress_callback=self.lifecycle_coordinator.visible_progress_callback(target),
                pending_mid_turn_callback=self.lifecycle_coordinator.pending_mid_turn_callback(target),
            )
            if claimed.memory_reply_binding is None
            and claimed.response_event_id is not None
            and not request.quiet
            and await should_use_streaming(
                self.locked.client(),
                claimed.room_id,
                requester_user_id=claimed.requester_id,
                enable_streaming=self.deps.runtime.config.defaults.enable_streaming,
            )
            else nullcontext()
        )
        async with progress_scope as progress:
            result = await self._continue_entity_call(
                claimed,
                request=request,
                target=target,
                tool_trace_collector=tool_trace,
                memory_exposures=identity._memory_exposures,
                on_tool_context=resume_memory.capture,
                recorder=recorder,
                progress=progress,
            )
        if isinstance(result, CompletedApprovalRun):
            current = await self.checkpoint_final_exposures(
                claimed.approval_id,
                claimed.claim_span_id,
                identity,
                resume_memory.context,
            )
            if current is None:
                return FinalDeliveryOutcome(ending=AwaitingApproval()), claimed
            outcome = await self.deps.delivery_gateway.deliver_final(
                FinalDeliveryRequest(
                    target=target,
                    existing_event_id=claimed.response_event_id,
                    response_text=result.response_text,
                    identity=identity,
                    tool_trace=tool_trace if claimed.show_tool_calls else None,
                    hidden_tool_trace=(
                        tuple(tool_trace) if request.silent_schedule and not claimed.show_tool_calls else ()
                    ),
                    extra_content=merge_response_extra_content(result.metadata_content, claimed.attachment_ids),
                    live_checkpoint=progress.live_checkpoint if progress is not None else None,
                    empty_reply_text=model_call_limit_notice(recorder, quiet=request.quiet),
                    run_succeeded=True,
                    run_link=ResponseRunLink(
                        session_id=claimed.session_id,
                        run_id=(recorder.run_id if recorder is not None else None) or claimed.run_id,
                        scope=claimed.history_scope,
                        execution_identity=claimed.execution_identity,
                    )
                    if claimed.memory_reply_binding is not None and claimed.history_scope is not None
                    else None,
                ),
            )
            return replace(outcome, login_fallback=result.login_fallback), current
        current = await self.deps.approval_store.approval_continuation(claimed.approval_id)
        if current is None or (current.state == "claimed" and current.claim_span_id != claimed.claim_span_id):
            return FinalDeliveryOutcome(ending=AwaitingApproval()), claimed
        if current.state in {"waiting", "ready"}:
            if current.memory_reply_binding is not None:
                return FinalDeliveryOutcome(ending=AwaitingApproval()), current
            return (
                FinalDeliveryOutcome(
                    ending=AwaitingApproval(),
                    event_id=current.response_event_id,
                    is_visible_response=True,
                    final_visible_body=result.response_text,
                    delivery_kind="edited",
                    extra_content={STREAM_STATUS_KEY: STREAM_STATUS_APPROVAL_PENDING},
                ),
                current,
            )
        presentation = await self._advance_pause(
            current,
            result,
            target=target,
            memory_exposures=identity._memory_exposures if current.memory_reply_binding else None,
        )
        current = await self.deps.approval_store.approval_continuation(claimed.approval_id) or claimed
        return _advanced_pause_outcome(current, presentation), current

    @with_ai_policy_scope(
        lambda *, self, claimed, **_: entity_ai_policy_scope(
            self.deps.runtime.config,
            claimed.entity_name,
            claimed.team_member_names,
        ),
    )
    async def _run_claimed_approval_lifecycle(
        self,
        claimed: ApprovalContinuation,
        *,
        target: MessageTarget,
    ) -> TurnEnding:
        """Run one claimed pause through the normal stoppable response lifecycle; return how it ended."""
        if claimed.invalid_memory_reply:
            ending = Failed(FailureCause.ERROR)
            await self._settle_claimed_resume_ending(claimed, ending, target=target)
            return ending
        request = self.approval_response_request(claimed, target=target)
        lease_cm = (
            self.active_runs.track(request.room_id, request.thread_id)
            if self.active_runs is not None and not request.quiet and not claimed.protected_reply
            else nullcontext()
        )
        async with lease_cm:
            # The resume writes into the reply it continues from its first step.
            progress = TurnProgress(delivery_started=True)
            refreshed = await self.locked.run_stoppable(
                request,
                self.locked.refresh_mid_turn_context_for_approval(request),
                delivery_started=progress.delivery_started,
                target=target,
            )
            if isinstance(refreshed, FinalDeliveryOutcome):
                await self._settle_claimed_resume_ending(claimed, refreshed.ending, target=target)
                return refreshed.ending
            telemetry = TurnTelemetry(
                self.deps.runtime.config,
                claimed.runtime_model_name,
                claimed.budget_fallback_from,
                routing_metadata=claimed.routing_metadata,
            )
            lifecycle = self.locked.build_lifecycle(
                request,
                response_kind=continuation_response_kind(claimed),
                telemetry=telemetry,
                memory_exposures=_restore_exposures(claimed),
                memory_reply_binding=claimed.memory_reply_binding,
            )
            recorder = TurnRecorder(telemetry=telemetry)
            post_effect_continuation = claimed
            resume_memory = _ResumeMemory()

            # A FINAL the resume queued is owed: the approval finishes it once Matrix has it, so the turn has answered.
            owed = FinalDeliveryOutcome(ending=Owed())

            async def continue_response(_message_id: str | None) -> FinalDeliveryOutcome:
                nonlocal post_effect_continuation
                try:
                    outcome, post_effect_continuation = await self._execute_claimed_approval(
                        claimed,
                        request=request,
                        target=target,
                        identity=lifecycle.identity,
                        resume_memory=resume_memory,
                        recorder=recorder,
                    )
                except (asyncio.CancelledError, Exception):
                    # The shielded read runs in a task without this resume's shutdown tag.
                    recover = not current_task_is_process_shutdown()
                    delivery, _span_outcome = await run_coroutine_until_complete(
                        self._read_final(claimed, recover=recover),
                    )
                    if delivery is None:
                        raise
                    if delivery.acknowledged_event_id is None:
                        return owed
                    return await self._approval_outcome_from_delivery(delivery)
                if (
                    not isinstance(outcome.ending, Completed | AwaitingApproval | Owed)
                    and (await self._read_final(claimed))[0]
                ):
                    # A FINAL the resume froze before it failed is the approval's to finish once Matrix has it.
                    return owed
                return outcome

            outcome = await self.locked.run_and_settle_locked_response(
                request,
                lifecycle=lifecycle,
                progress=progress,
                response_function=continue_response,
                build_post_response_outcome=lambda final: self._approval_post_response_outcome(
                    post_effect_continuation,
                    target=target,
                    final=final,
                ),
                post_response_deps=lambda: self._approval_post_response_deps(
                    post_effect_continuation,
                    lifecycle.identity._memory_exposures,
                    resume_context=resume_memory.context,
                ),
            )
            ending = outcome.ending
            await self._settle_claimed_resume_ending(post_effect_continuation, ending, target=target)
        if not claimed.participation_turn and claimed.memory_reply_binding is None:
            self.locked.queue_fallback_login_notice(request, outcome)
        return ending

    async def _settle_claimed_resume_ending(
        self,
        continuation: ApprovalContinuation,
        ending: TurnEnding,
        *,
        target: MessageTarget,
    ) -> None:
        """Apply the post-lifecycle continuation step for one claimed resume ending."""
        match ending:
            case Completed():
                step = next_step(await self._facts(continuation, recover=True), Resumed("completed"))
                if not await self._run_step(continuation, step, target=target):
                    msg = "Approval continuation final delivery was not durably acknowledged"
                    raise RuntimeError(msg)
            case Cancelled() | Failed() | Suppressed():
                # A hook's suppression of a resumed answer fails the approval, as an error does.
                step = next_step(
                    await self._facts(continuation, recover=True),
                    Resumed("failed", approval_failure(ending)),
                )
                await self._run_step(
                    continuation,
                    step,
                    target=continuation_target(continuation),
                )
            case AwaitingApproval() | Owed():
                pass

    async def _approval_outcome_from_delivery(self, delivery: MatrixDelivery) -> FinalDeliveryOutcome:
        """Restore semantic lifecycle facts from one frozen approval FINAL and the reply it answered."""
        acknowledged_event_id = delivery.acknowledged_event_id
        if acknowledged_event_id is None:
            msg = "Approval final delivery is not acknowledged"
            raise RuntimeError(msg)
        event_id = delivery.edits_event_id or acknowledged_event_id
        assert delivery.payload is not None
        payload = dict(delivery.payload)
        nested = payload.get("m.new_content")
        visible = cast("dict[str, Any]", nested) if isinstance(nested, dict) else payload
        semantic = delivery.result if isinstance(delivery.result, dict) else {}
        interactive_metadata = InteractiveMetadata.from_metadata(semantic.get("interactive"))
        reply = None if delivery.reply_id is None else await self.deps.replies.store.replies.load(delivery.reply_id)
        span = None if delivery.span_id is None else await self.deps.replies.store.replies.span(delivery.span_id)
        if reply is None or span is None:
            msg = "Approval final delivery has no reply records"
            raise RuntimeError(msg)
        # What the FINAL showed: the final transform's display when it reshaped the answer.
        body, _trace = render_body(decode_presentation(reply.possibly_shown or reply.presentation))
        return FinalDeliveryOutcome(
            # A frozen FINAL may be the failure or cancellation its span ended with.
            ending=_ending_of_span(span),
            event_id=event_id,
            is_visible_response=True,
            final_visible_body=body,
            delivery_kind="edited" if delivery.edits_event_id is not None else "sent",
            extra_content=visible,
            interactive_metadata=interactive_metadata,
        )

    @with_ai_policy_scope(
        lambda *, self, continuation, **_: entity_ai_policy_scope(
            self.deps.runtime.config,
            continuation.entity_name,
            continuation.team_member_names,
        ),
    )
    async def _finalize_frozen_final(
        self,
        continuation: ApprovalContinuation,
        *,
        target: MessageTarget,
    ) -> bool:
        """Finalize an acknowledged FINAL the resume froze, as its response lifecycle would have, then finish.

        Returns whether a FINAL was there to finalize.
        """
        delivery, _span_outcome = await self._read_final(continuation)
        if delivery is None:
            return False
        if continuation.memory_destination is None:
            # A failed resume can still hold the claim it read before checkpointing FINAL.
            current = await self.deps.approval_store.approval_continuation(continuation.approval_id)
            if current is None:
                return False
            continuation = current
        if continuation.invalid_memory_reply:
            # An acknowledgement may settle, but an untrusted continuation cannot drive post-response publishers.
            return await self.deps.replies.finish_approval(continuation.approval_id)
        recovered_outcome = await self._approval_outcome_from_delivery(delivery)
        request = self.approval_response_request(continuation, target=target)
        lifecycle = self.locked.build_lifecycle(
            request,
            response_kind=continuation_response_kind(continuation),
            memory_exposures=_restore_exposures(continuation),
            memory_reply_binding=continuation.memory_reply_binding,
        )
        settled = self.locked.pending_turn_end(continuation.turn_id)
        run = settled.run if settled is not None else None
        registry = self.deps.delivery_gateway.deps.response_hooks.hook_context.registry
        terminal_events = (EVENT_MESSAGE_AFTER_RESPONSE, EVENT_MESSAGE_CANCELLED, EVENT_TURN_ENDED)
        if run is None and any(registry.has_hooks(event) for event in terminal_events):
            run = await self._persisted_run_telemetry(continuation)
        await lifecycle.finalize(
            recovered_outcome,
            build_post_response_outcome=lambda final: self._approval_post_response_outcome(
                continuation,
                target=target,
                final=final,
            ),
            post_response_deps=lambda: self._approval_post_response_deps(
                continuation,
                lifecycle.identity._memory_exposures,
            ),
            run=run,
        )
        if not await self.deps.replies.finish_approval(continuation.approval_id):
            msg = "Recovered approval final delivery lost its journal ownership"
            raise RuntimeError(msg)
        return True

    def approval_response_request(
        self,
        continuation: ApprovalContinuation,
        *,
        target: MessageTarget,
    ) -> ResponseRequest:
        """Rebuild the original response's envelope, sources, correlation, and turn for resumed hooks and post-effects.

        The resumed reply continues the paused turn, under its turn ID.
        It carries no contact: a contact turn offers no function that asks for approval, so it never pauses.
        """
        envelope = MessageEnvelope(
            source_event_id=continuation.source_event_ids[0],
            target=target,
            body=continuation.request_body,
            attachment_ids=continuation.attachment_ids,
            mentioned_agents=continuation.mentioned_agents,
            agent_name=continuation.entity_name,
            origin=continuation.origin,
            hook_source=continuation.hook_source,
            message_received_depth=continuation.message_received_depth,
            dispatch_policy_source_kind=continuation.dispatch_policy_source_kind,
        )
        return ResponseRequest(
            thread_history=self._approval_memory_history(continuation),
            prompt=envelope.body,
            response_envelope=envelope,
            sources=continuation.sources,
            existing_event_id=continuation.response_event_id,
            user_id=continuation.requester_id,
            attachment_ids=continuation.attachment_ids,
            correlation_id=continuation.correlation_id,
            turn_id=continuation.turn_id,
            scheduled_history_budget=continuation.scheduled_history_budget,
            silent_schedule=continuation.silent_schedule,
            participating_agent_names=continuation.team_member_names or (continuation.entity_name,),
        )

    def _approval_post_response_outcome(
        self,
        continuation: ApprovalContinuation,
        *,
        target: MessageTarget,
        final: FinalDeliveryOutcome,
    ) -> ResponseOutcome:
        """Build normal post-response facts for one resumed native run."""
        return ResponseOutcome(
            response_run_id=final.response_run_id or continuation.run_id,
            run_succeeded=final.completed,
            response_target=target,
            thread_summary_message_count_hint=continuation.thread_summary_message_count_hint,
            thread_summary_entity_name=continuation.entity_name,
            turn_disallows_tools=continuation.origin.restrictions.no_tools,
        )

    def _approval_post_response_deps(
        self,
        continuation: ApprovalContinuation,
        memory_exposures: list[MemoryExposure],
        *,
        resume_context: ToolRuntimeContext | None = None,
    ) -> PostResponseEffectsDeps:
        """Build normal post-response dependencies for a continued run."""
        return self.deps.post_response_effects.build_deps(
            room_id=continuation.room_id,
            membership_turn_id=continuation.source_event_ids[0],
            queue_memory_persistence=self._approval_memory_persistence(
                continuation,
                memory_exposures,
                resume_context=resume_context,
            ),
            # A continuation keeps its turn's source events, so a run paused for approval is verified when it ends.
            # The resumed reply reports the whole turn's cost, but the usage stored before the pause may already be in a
            # scan, possibly of an earlier month, so its cost is not dated and budgets recount instead.
            notify_response_finished=self.locked.response_finished_notifier(
                continuation.sources.logical_source_event_ids,
                continuation.requester_id,
                None,
            ),
            persist_response_event_id=self._approval_response_event_persistence(continuation),
        )

    @staticmethod
    def _approval_memory_history(
        continuation: ApprovalContinuation,
    ) -> tuple[ResolvedVisibleMessage, ...]:
        """Rebuild the sender/body history consumed by conversation memory."""
        return tuple(
            ResolvedVisibleMessage.synthetic(
                sender=turn.sender,
                body=turn.body,
                event_id=f"$approval-memory-{continuation.approval_id}-{index}",
                thread_id=continuation.thread_id,
            )
            for index, turn in enumerate(continuation.memory_thread_history)
        )

    def _approval_memory_persistence(
        self,
        continuation: ApprovalContinuation,
        memory_exposures: list[MemoryExposure],
        *,
        resume_context: ToolRuntimeContext | None = None,
    ) -> Callable[[], None] | None:
        """Return the normal memory handoff for a completed continuation."""
        if resume_context is None:
            # A recovered acknowledged FINAL has no resumed tool context in this process.
            config = self.deps.runtime.config
            plugins = config_plugins(config, self.deps.runtime_paths)
            hooks = self.deps.tool_runtime.hook_context.bindings()
        else:
            config, plugins, hooks = resume_context.config, resume_context.plugins, resume_context.hooks
        scope = _approval_memory_scope(continuation, config)
        if scope is None:
            return None
        agent_name, team_name = scope
        return self.locked.memory_persistence(
            expected_destination=continuation.memory_destination if resume_context is None else None,
            agent_name=agent_name,
            team_name=team_name,
            config=config,
            plugins=plugins,
            hooks=hooks,
            turn_id=continuation.turn_id,
            memory_exposures=memory_exposures,
            session_id=continuation.session_id,
            execution_identity=continuation.execution_identity,
            prompt=(
                continuation.memory_prompt if continuation.memory_prompt is not None else continuation.request_body
            ),
            thread_history=self._approval_memory_history(continuation),
            user_id=continuation.requester_id,
            hook_source=continuation.hook_source,
            origin=continuation.origin,
        )

    def _approval_response_event_persistence(
        self,
        continuation: ApprovalContinuation,
    ) -> Callable[[str, str], Awaitable[None]] | None:
        """Return the normal run-to-Matrix event linkage for a resumed response."""
        history_scope = continuation.history_scope
        if history_scope is None:
            if continuation.entity_kind == "team":
                return None
            history_scope = self.deps.state_writer.history_scope()
        return self.locked.build_persist_response_event_id_effect(
            session_id=continuation.session_id,
            scope=history_scope,
            execution_identity=continuation.execution_identity,
        )

    async def _resume_fork_attachments(
        self,
        continuation: ApprovalContinuation,
        *,
        target: MessageTarget,
    ) -> tuple[tuple[str, ...], tuple[str, ...], frozenset[tuple[str, str]]]:
        """Recheck incoming and runtime attachment IDs separately against the resumed conversation."""
        if not (continuation.attachment_ids or continuation.runtime_attachment_ids):
            return (), (), frozenset()
        parent_scopes: frozenset[tuple[str, str]] = frozenset()
        authorized_parent_refs: frozenset[tuple[str, str, str]] = frozenset()
        if target.resolved_thread_id is not None:
            try:
                history = await self.deps.resolver.fetch_thread_history(
                    target.room_id,
                    target.resolved_thread_id,
                    requester_id=continuation.requester_id,
                )
            except Exception as exc:
                self.deps.logger.warning(
                    "Failed to refresh fork parent scopes for approval continuation; continuing without parent scopes",
                    room_id=target.room_id,
                    thread_id=target.resolved_thread_id,
                    error=str(exc),
                )
            else:
                parent_scopes = fork_parent_scopes(
                    history,
                    target.resolved_thread_id,
                    room_id=target.room_id,
                )
                if parent_scopes:
                    authorized_parent_refs = frozenset(
                        parent_attachment_refs_in_history(
                            history,
                            room_id=target.room_id,
                            parent_scopes=parent_scopes,
                        ),
                    )
        storage_path = self.deps.tool_runtime.storage_path

        def authorized_ids(attachment_ids: tuple[str, ...], *, require_thread: bool) -> tuple[str, ...]:
            allowed: list[str] = []
            for attachment_id in attachment_ids:
                record = load_attachment(storage_path, attachment_id)
                if record is None:
                    continue
                if (
                    record.room_id == target.room_id
                    and (not require_thread or record.thread_id == target.resolved_thread_id)
                ) or (record.room_id, record.thread_id, record.attachment_id) in authorized_parent_refs:
                    allowed.append(record.attachment_id)
            return tuple(allowed)

        return (
            authorized_ids(continuation.attachment_ids, require_thread=False),
            authorized_ids(continuation.runtime_attachment_ids, require_thread=True),
            parent_scopes,
        )

    async def _continue_entity_call(
        self,
        continuation: ApprovalContinuation,
        *,
        request: ResponseRequest,
        target: MessageTarget,
        tool_trace_collector: list[ToolTraceEntry],
        memory_exposures: Sequence[MemoryExposure] | None = None,
        on_tool_context: Callable[[ToolRuntimeContext], None] | None = None,
        recorder: TurnRecorder | None = None,
        progress: ProgressPublisher | None,
    ) -> CompletedApprovalRun | PausedAttempt:
        execution_identity = continuation.execution_identity
        (
            resumed_attachment_ids,
            runtime_attachment_ids,
            resumed_fork_parent_scopes,
        ) = await self._resume_fork_attachments(
            continuation,
            target=target,
        )
        tool_context = self.deps.tool_runtime.build_turn_context(
            target,
            user_id=continuation.requester_id,
            agent_name=continuation.entity_name,
            active_model_name=continuation.runtime_model_name,
            attachment_ids=resumed_attachment_ids,
            fork_parent_scopes=resumed_fork_parent_scopes,
            correlation_id=correlation_id_for_request(request),
            source_envelope=request.response_envelope,
            turn_id=request.turn_id,
        )
        if tool_context.execution_identity != execution_identity:
            msg = "Approval continuation execution identity no longer matches its target"
            raise RuntimeError(msg)
        # The resumed run's calls read as its turn's did: shown only where its reply shows them and the turn is not quiet.
        tool_context = replace(
            tool_context,
            runtime_attachment_ids=list(runtime_attachment_ids),
            _memory_exposures=memory_exposures,
            _memory_reply_binding=continuation.memory_reply_binding,
            tool_calls_shown=continuation.show_tool_calls and not request.quiet,
            _matrix_reply_available=continuation.memory_reply_binding is None
            and request.contact is None
            and not request.quiet,
        )
        if on_tool_context is not None:
            on_tool_context(tool_context)
        # The agent's or team's new runs get the hook's instructions and, after them, a silent schedule's quiet-delivery
        # guidance, as its turn did; a run that paused keeps the system prompt it stored.
        request = await self.deps.request_preparer.with_system_enrichment(
            request,
            target_member_names=continuation.team_member_names or None,
        )
        system_enrichment_items = with_silent_schedule_delivery(
            request.system_enrichment_items,
            request.response_envelope,
        )
        paused_answer = _paused_answer(continuation.buffered_presentation)
        guard = guarded_room(target.room_id) if continuation.memory_reply_binding is not None else nullcontext()
        with (
            guard,
            approval_receipt_context((*continuation.earlier_calls, *continuation.calls), run_id=continuation.run_id),
        ):
            async with response_typing_indicator(
                self.locked.client(),
                request,
                response_run_id=continuation.run_id,
                active_runs=self.active_runs if not continuation.protected_reply else None,
            ):
                if continuation.entity_kind == "team":
                    team_model_name = continuation_model(
                        self.deps.runtime.config,
                        self.deps.runtime_paths,
                        continuation,
                    ).model_name
                    # A continuation stored without its model learns it here, before the resume shows any progress.
                    note_reply_model(self.deps.runtime.config, team_model_name)
                    with tool_runtime_context(tool_context):
                        result = await continue_paused_team_run(
                            member_names=continuation.team_member_names,
                            mode=TeamMode(continuation.team_mode or "coordinate"),
                            config=self.deps.runtime.config,
                            runtime_paths=self.deps.runtime_paths,
                            execution_identity=execution_identity,
                            session_id=continuation.session_id,
                            run_id=continuation.run_id,
                            user_id=continuation.requester_id,
                            configured_team_name=continuation.entity_name,
                            model_name=team_model_name,
                            refresh_scheduler=self.locked.knowledge_refresh_scheduler(),
                            member_model_names=dict(continuation.team_member_model_names) or None,
                            approval_calls=continuation.calls,
                            history_scope=continuation.history_scope,
                            replay_stored_history=not continuation.history_replay_disabled,
                            prior_tool_trace=paused_answer.tool_trace,
                            prior_presentation_state=paused_answer.team_state,
                            show_tool_calls=continuation.show_tool_calls,
                            tool_trace_collector=tool_trace_collector,
                            telemetry=recorder.telemetry if recorder is not None else None,
                            progress=progress,
                            system_enrichment_items=system_enrichment_items,
                            quiet=request.quiet,
                            live_ai_run=(
                                span_handle.ai_run_progress if (span_handle := current_span()) is not None else None
                            ),
                        )
                else:
                    result = await self._approval_execution.continue_run(
                        continuation,
                        paused_answer=paused_answer,
                        tool_context=tool_context,
                        tool_trace_collector=tool_trace_collector,
                        turn_recorder=recorder,
                        progress=progress,
                        system_enrichment_items=system_enrichment_items,
                        quiet=request.quiet,
                        cli_approval_scope=self._cli_approval_handler_scope(
                            request=request,
                            progress=TurnProgress(),
                            history_scope=continuation.history_scope or self.deps.state_writer.history_scope(),
                            target=target,
                            show_tool_calls=continuation.show_tool_calls,
                            settle_terminal=False,
                            tool_context=tool_context,
                            budget_fallback_from=continuation.budget_fallback_from,
                            routing_metadata=continuation.routing_metadata,
                        ),
                    )
        if (
            isinstance(result, CompletedApprovalRun)
            and target.resolved_thread_id is not None
            and target.resolved_thread_id in tool_context.resolved_thread_ids
        ):
            result = replace(result, metadata_content={**result.metadata_content, RESOLVED_IN_TURN_KEY: True})
        return result

    async def run_owned_approvals(
        self,
        owned: ApprovalContinuation,
        *,
        request: ResponseRequest,
        target: MessageTarget,
    ) -> None:
        """Run, recover, or settle each generation of the approval that owns a response's source."""
        step = next_step(await self._facts(owned, recover=True), Dispatch())
        while True:
            self.deps.logger.info(
                "response_source_owned_by_approval_continuation",
                source_event_id=request.response_envelope.source_event_id,
                approval_id=owned.approval_id,
                approval_state=owned.state,
            )
            if not isinstance(step, Resume):
                await self._run_step(owned, step, target=target)
                return
            config, paths = self.deps.runtime.config, self.deps.runtime_paths
            admission = contact_admission(
                config,
                paths,
                room_id=owned.room_id,
                agent_name=self.deps.agent_name,
                sender_ids=filter(None, (owned.requester_id, request.response_envelope.origin.transport_sender_id)),
            )
            contact_refused = admission is not None and admission.requester_id is None
            if contact_refused or not is_sender_allowed_for_entity_replies_in_room(
                owned.requester_id,
                reply_authorization_entity_names(config, owned.entity_name, owned.team_member_names),
                config,
                owned.room_id,
                paths,
                self.deps.runtime.agent_reply_memberships,
                require_resolved_membership=True,
            ):
                await self._run_step(owned, Settle(_UNAUTHORIZED), target=target)
                return
            # Each claimed generation runs in its own resume span.
            async with self.deps.replies.span_scope() as resume_slot:
                claimed = await self._claim_owned_approval(owned, slot=resume_slot)
                if claimed is None:
                    return
                suspended = await self._run_owned_approval_continuation(claimed, target=target)
            if not suspended:
                return
            current = await self.deps.approval_store.approval_continuation_for_source(
                request.response_envelope.source_event_id,
            )
            if current is None or current.approval_id != claimed.approval_id:
                return
            advanced = current.generation > claimed.generation
            step = next_step(await self._facts(current, recover=True), Resumed("suspended", advanced=advanced))
            if not isinstance(step, Resume):
                await self._run_step(current, step, target=target)
                return
            owned = current

    async def _run_owned_approval_continuation(
        self,
        claimed: ApprovalContinuation,
        *,
        target: MessageTarget,
    ) -> bool:
        """Run a claimed generation; return whether it suspended again."""
        try:
            ending = await self._run_claimed_approval_lifecycle(claimed, target=target)
        except asyncio.CancelledError as error:
            # A shutdown that hands this run to a successor runtime records it as
            # restart-interrupted and leaves the span as a crash would, for that
            # runtime to hand back to replay. Read here: the detached task that
            # ends the span is no shutdown task.
            process_shutdown = current_task_is_process_shutdown()
            failure = (
                ApprovalFailure(ApprovalFailureKind.SHUTDOWN)
                if process_shutdown
                else cancelled_failure(classify_cancel_source(error))
            )
            if not process_shutdown:
                await run_coroutine_until_complete(self._end_live_resume_span())
            step = await run_coroutine_until_complete(
                self._end_resume(claimed, Resumed("cancelled", failure), target=target, recover=not process_shutdown),
            )
            if isinstance(step, Fence):
                raise
            return False
        except Exception as error:
            if isinstance(error, StructuredReplyError):
                error_info = error.error_info
            else:
                handle = current_span()
                live_model = handle.reply_model if handle is not None else None
                fallback_model = (
                    model_payload(self.deps.runtime.config, claimed.runtime_model_name)
                    if live_model is None and claimed.runtime_model_name is not None
                    else None
                )
                model_label, provider = model_error_labels(live_model if live_model is not None else fallback_model)
                error_info = describe_reply_error(
                    error,
                    runtime_paths=self.deps.runtime_paths,
                    model_label=model_label,
                    provider=provider,
                ).to_wire()
            failure = ApprovalFailure(ApprovalFailureKind.ERROR, str(error) or None, error_info=error_info)
            process_shutdown = current_task_is_process_shutdown()
            if not process_shutdown:
                await self._end_live_resume_span()
            await self._end_resume(claimed, Resumed("raised", failure), target=target, recover=not process_shutdown)
            return False
        return isinstance(ending, AwaitingApproval | Owed)

    async def _end_resume(
        self,
        claimed: ApprovalContinuation,
        trigger: Resumed,
        *,
        target: MessageTarget,
        recover: bool = True,
    ) -> Step:
        """Read (and optionally recover) the resume's FINAL, or fence its observed claim; return the step run."""
        try:
            step = next_step(await self._facts(claimed, recover=recover), trigger)
            if isinstance(step, Finish):
                await self._run_step(claimed, step, target=target)
                return step
        except Exception:
            self.deps.logger.exception(
                "approval_final_recovery_failed_before_failure_fence",
                approval_id=claimed.approval_id,
            )
            step = next_step(self._observed_facts(claimed), trigger)
        if not isinstance(step, Settle):
            await self._run_step(claimed, step, target=target)
            return step
        self.deps.logger.exception("approval_continuation_failed", approval_id=claimed.approval_id)
        # The fence names the claim the resume observed before its settlement reads anything more.
        failing = await self._request_failure(claimed, step.failure)
        if failing is not None:
            await self._run_step(failing, step, target=target)
        return step

    async def _end_live_resume_span(self) -> None:
        """End a resume span its lifecycle left running, before the continuation's failure settles the reply."""
        handle = current_span()
        if handle is None or handle.exited or handle.span.kind is not rl.SpanKind.APPROVAL_RESUME:
            return
        now_ns = time.time_ns()
        # The rules leave a resume span's end to its approval, whether a Stop or a failure ended it.
        await self.deps.delivery_gateway.end_reply_span(
            handle,
            lambda reply, span: rl.fail(reply, span, None, now_ns=now_ns),
        )

    async def _claim_owned_approval(
        self,
        owned: ApprovalContinuation,
        *,
        slot: SpanSlot,
    ) -> ApprovalContinuation | None:
        """Claim a ready continuation together with its reply's resume span."""
        claimed, handle = await self.deps.replies.claim_approval_resume(
            owned,
            placeholder=TEAM_PLACEHOLDER if owned.entity_kind == "team" else AGENT_PLACEHOLDER,
        )
        slot.handle = handle
        return claimed

    async def _persisted_run_telemetry(self, continuation: ApprovalContinuation) -> RunTelemetry | None:
        """Read the continuation's run and spent attempts in its own session."""
        config = self.deps.runtime.config
        scope = continuation.history_scope
        try:
            if scope is None:
                scope = (
                    HistoryScope(kind="agent", scope_id=continuation.entity_name)
                    if continuation.entity_kind == "agent"
                    else resolve_bound_team_scope(
                        member_names=continuation.team_member_names,
                        config=config,
                        team_name=continuation.entity_name,
                        requester_user_id=continuation.execution_identity.requester_id,
                    )
                )
            store, record = await run_session_storage_operation(
                partial(
                    create_scope_session_storage,
                    scope=scope,
                    config=config,
                    runtime_paths=self.deps.runtime_paths,
                    execution_identity=continuation.execution_identity,
                ),
                lambda opened: (opened, _read_continuation_run(continuation, opened)),
                session_id=continuation.session_id,
            )
            if record is not None:
                record.prior_provider_calls = await prior_approval_provider_calls(record, store)
                return project_run_telemetry(
                    record,
                    config,
                    model_name=continuation.runtime_model_name,
                    budget_fallback_from=continuation.budget_fallback_from,
                )
        except Exception:
            self.deps.logger.exception("approval_run_telemetry_unavailable", approval_id=continuation.approval_id)
        return None

    async def end_paused_turn(self, ended: EndedApproval) -> None:
        """End the turn of a paused reply whose approval ended, as the state its end left the reply in says.

        A reply its approval released to replay ended nothing: its sources answer again. A completed reply can hide how
        its run ended, such as an error that became its text, so how the run ended, when it settled here, says more.
        """
        continuation = ended.continuation
        settled = self.locked.take_turn_end(continuation.turn_id)
        outcome = _TURN_OUTCOMES.get(ended.reply_state)
        if outcome is None:
            return
        if outcome is TurnOutcome.COMPLETED and settled is not None:
            outcome = settled.outcome
        if not self.deps.delivery_gateway.deps.response_hooks.hook_context.registry.has_hooks(EVENT_TURN_ENDED):
            return
        run = (settled.run if settled is not None else None) or await self._persisted_run_telemetry(continuation)
        request = self.approval_response_request(continuation, target=continuation_target(continuation))
        lifecycle = self.locked.build_lifecycle(request, response_kind=continuation_response_kind(continuation))
        await lifecycle.end_turn(TurnEnd(outcome, run, continuation.routing_metadata))

    async def recover_approval_final(self, approval_id: str) -> bool:
        """Finish one paused reply whose entity is gone through its final answer, under its original bot principal."""
        continuation = await self.deps.approval_store.approval_continuation(approval_id)
        if continuation is None:
            return True
        target = continuation_target(continuation)
        request = self.approval_response_request(continuation, target=target)

        async def recover() -> bool:
            # The orchestrator's recovery discards a paused reply with no answer itself.
            step = next_step(await self._facts(continuation, recover=True), OwnerUnavailable())
            return await self._run_step(continuation, step, target=target)

        return await self.lifecycle_coordinator.run_locked_response(
            target=target,
            response_envelope=request.response_envelope,
            pipeline_timing=None,
            locked_operation=recover,
            signal_queued_message=False,
        )

    async def _cli_exit(self, source_event_id: str, trigger: CliExit) -> None:
        """Run what a minimal-mode response's approval scope leaves its paused reply to do as it ends."""
        current = await self.deps.approval_store.approval_continuation_for_source(source_event_id)
        if current is None:
            return
        step = next_step(await self._facts(current, recover=False), trigger)
        await self._run_step(current, step, target=continuation_target(current))

    # -----------------------------------------------------------------------
    # Steps

    async def _facts(self, continuation: ApprovalContinuation, *, recover: bool) -> ContinuationFacts:
        """Read the facts the rules decide by, recovering FINAL delivery first when ``recover`` asks for it."""
        store = self.deps.replies.store
        final, final_span_outcome = await self._read_final(continuation, recover=recover)
        claim = None if continuation.claim_span_id is None else await store.replies.span(continuation.claim_span_id)
        return continuation_facts(
            continuation,
            runtime_generation=self.deps.approval_runtime_generation,
            final=final,
            final_span_outcome=final_span_outcome,
            claim_outcome=None if claim is None else claim.outcome,
        )

    def _observed_facts(self, continuation: ApprovalContinuation) -> ContinuationFacts:
        """Return the facts of a continuation as observed, taking it to have no final answer."""
        return continuation_facts(
            continuation,
            runtime_generation=self.deps.approval_runtime_generation,
            final=None,
            final_span_outcome=None,
        )

    async def _run_step(self, observed: ApprovalContinuation, step: Step, *, target: MessageTarget) -> bool:
        """Run one step of the paused reply ``observed``; return whether its reply now answers its turn."""
        match step:
            case Finish(finalize=True):
                return await self._finalize_frozen_final(observed, target=target)
            case Finish():
                return await self.deps.replies.finish_approval(observed.approval_id)
            case Settle(failure=failure):
                return await self._settle(observed, failure)
            case Release(failure=failure):
                await self._release_to_replay(observed, failure)
            case Fence(failure=failure):
                await self._request_failure(observed, failure)
            case WakeSources():
                self.deps.retry_approval_sources(observed.room_id, observed.source_event_ids)
            case Wait() | Resume() | DiscardUnavailable():
                # Waiting does nothing; a dispatch resumes, and the orchestrator's recovery discards, themselves.
                pass
            case _:
                assert_never(step)
        return False

    async def _read_final(
        self,
        continuation: ApprovalContinuation,
        *,
        recover: bool = False,
    ) -> tuple[MatrixDelivery | None, rl.SpanOutcome | None]:
        """Read the continuation's FINAL and the outcome of its span, retrying an unsent one's delivery first when asked."""
        store = self.deps.replies.store
        final, span_outcome = await read_final(store, continuation)
        if recover and final is not None and final.acknowledged_event_id is None and not final.permanently_failed:
            await self.deps.delivery_gateway.recover_deliveries()
            final, span_outcome = await read_final(store, continuation)
        return final, span_outcome

    async def _request_failure(
        self,
        continuation: ApprovalContinuation,
        failure: ApprovalFailure,
    ) -> ApprovalContinuation | None:
        """Fence exactly the state a failed lifecycle observed and wake settlement."""
        if continuation.protected_reply and failure.kind is ApprovalFailureKind.ERROR:
            failure = ApprovalFailure(ApprovalFailureKind.ERROR)
        failing = await self.deps.approval_store.request_approval_failure(
            continuation.approval_id,
            failure,
            expected_state=continuation.state,
            expected_generation=continuation.generation,
            expected_runtime_generation=continuation.runtime_generation,
        )
        if failing is not None:
            self.deps.retry_approval_sources(failing.room_id, failing.source_event_ids)
        return failing

    async def _settle(self, observed: ApprovalContinuation, failure: ApprovalFailure) -> bool:
        """Settle a failed paused reply: fence it, expire its cards, cancel its delegations, and end its reply.

        The fence names the state the step was decided from, unless the paused reply
        already fails. The reply ends without a note when it is gone or its
        final answer settled, and shows the failure's note otherwise.
        """
        current = await self.deps.approval_store.approval_continuation(observed.approval_id)
        if current is None:
            return True
        final, span_outcome = await self._read_final(current)
        if final is not None and not final.permanently_failed and span_outcome is rl.SpanOutcome.COMPLETED:
            return False
        current = await self._prepare_failure(current if current.state == "failing" else observed, failure)
        if current is None:
            return False
        after_commit = (
            partial(self._complete_refused_protected_final, current, final)
            if current.protected_reply and not current.invalid_memory_reply and final is not None
            else None
        )
        if await self.deps.replies.finish_approval(current.approval_id, after_commit=after_commit):
            return True
        if current.response_event_id is None or current.protected_reply:
            return False
        written = await self.deps.delivery_gateway.write_approval_failure_note(
            current.response_event_id,
            approval_id=current.approval_id,
            note=_FAILURE_NOTES.get(failure.kind, NoteKind.ERROR),
            text=failure.reason,
            target=continuation_target(current),
            model_name=current.runtime_model_name,
            error_info=failure.error_info if failure.kind is ApprovalFailureKind.ERROR else None,
            turn_restrictions=current.origin.restrictions,
            silent_schedule=current.silent_schedule,
        )
        # The reply's records show the note; the finish ends the reply.
        return written and await self.deps.replies.finish_approval(current.approval_id)

    async def _complete_refused_protected_final(
        self,
        continuation: ApprovalContinuation,
        final: MatrixDelivery,
    ) -> None:
        """Apply the private effects an owed protected answer left to approval recovery, even on refusal."""
        run_succeeded = (final.result or {}).get(RUN_SUCCEEDED_RESULT_KEY)
        if not final.permanently_failed or not isinstance(run_succeeded, bool):
            return
        await apply_post_response_effects(
            FinalDeliveryOutcome(ending=Failed(FailureCause.DELIVERY_FAILED)),
            ResponseOutcome(
                run_succeeded=run_succeeded,
                response_target=continuation_target(continuation),
                protected_reply=True,
            ),
            self._approval_post_response_deps(continuation, _restore_exposures(continuation)),
        )

    async def _release_to_replay(self, continuation: ApprovalContinuation, failure: ApprovalFailure) -> None:
        """End an interrupted continuation's cards and release it: its sources go back to replay unless a Stop ends the reply."""
        current = await self._prepare_failure(continuation, failure)
        if current is not None:
            await self.deps.replies.release_approval(current.approval_id, current.generation)

    async def _prepare_failure(
        self,
        continuation: ApprovalContinuation,
        failure: ApprovalFailure,
    ) -> ApprovalContinuation | None:
        """Fence a continuation for failure, expire its cards, and cancel its delegations; ``None`` when that failed."""
        manager = approval_manager.get_approval_store()
        current = await prepare_approval_failure(
            continuation,
            failure,
            request_failure=partial(self._request_failure, continuation),
            expire_cards=None if manager is None else manager.expire_continuation_cards,
        )
        if current is None:
            return None
        await cancel_approval_delegations(
            current,
            config=self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
            reason=failure.reason,
        )
        return current
