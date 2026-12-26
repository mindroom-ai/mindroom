"""Dispatch one turn from the coalescing gate's exit to its recorded outcome: prepare, decide, execute, record."""

from __future__ import annotations

import asyncio
import time
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from mindroom.ai_policy import entity_ai_policy_scope, with_ai_policy_scope
from mindroom.attachments.storage import parse_attachment_ids_from_event_source
from mindroom.authorization import ReplyMembershipPendingError, addressable_responder_names, is_requester_joined_to_room
from mindroom.background_tasks import create_background_task
from mindroom.bot_runtime_view import RunPhase
from mindroom.coalescing.batch import build_prepared_turn
from mindroom.constants import (
    ATTACHMENT_IDS_KEY,
    ORIGINAL_SENDER_KEY,
    ROUTER_AGENT_NAME,
    VOICE_PREFIX,
    VOICE_RAW_AUDIO_FALLBACK_KEY,
    VOICE_TRANSCRIPT_KEY,
    RuntimePaths,
)
from mindroom.dispatch_handoff import PreparedIngress, room_level_context_event
from mindroom.dispatch_replay_guard import (
    has_newer_unresponded_in_thread,
    has_newer_unresponded_journal_thread_event,
)
from mindroom.dispatch_source import (
    EXTERNAL_TRIGGER_SOURCE_KIND,
    REACTIVE_TRIGGER_SOURCE_KIND,
    SCHEDULED_SOURCE_KIND,
    ScheduledHistoryBudget,
    scheduled_history_limit_from_content,
)
from mindroom.entity_resolution import current_internal_sender_ids, entity_identity_registry
from mindroom.hooks.execution import bot_judgment_observation
from mindroom.hooks.ingress import hook_ingress_policy
from mindroom.hooks.types import EVENT_BOT_READY, split_hook_source
from mindroom.logging_config import bound_log_context
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.media import is_matrix_media_msgtype
from mindroom.matrix.member_display_names import room_member_display_names
from mindroom.matrix.thread_diagnostics import (
    THREAD_HISTORY_ROOM_RECOVERY_TRUNCATED_DIAGNOSTIC,
    is_thread_history_degraded,
)
from mindroom.matrix.thread_forks import fork_parent_thread_id, fork_reference
from mindroom.matrix.thread_history_result import ThreadHistoryResult
from mindroom.matrix_content_keys import (
    EXTERNAL_TRIGGER_ID_KEY,
    NON_TURN_META_NOTICE_CONTENT_KEYS,
    REACTIVE_TRIGGER_ID_KEY,
    ROUTE_EVENT_TYPE,
    ROUTE_HAS_MEDIA_KEY,
    ROUTE_PROMPT_FILE_KEY,
    ROUTE_PROMPT_STRUCTURED_KEY,
    ROUTE_REVISION_KEY,
    ROUTE_TEAM_OWNER_KEY,
    ROUTE_TOO_LARGE_KEY,
    ROUTE_TOO_LARGE_NOTICE,
    ROUTE_VOICE_TRANSCRIPTS_KEY,
    SCHEDULED_HISTORY_LIMIT_KEY,
    SCHEDULED_MODEL_KEY,
    SCHEDULED_TASK_ID_KEY,
    SILENT_SCHEDULE_RUN_CONTENT_KEY,
    THREAD_SUMMARY_CONTENT_KEY,
)
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_admission import ResponseAdmissionRefusedError
from mindroom.response_payload_preparation import (
    DispatchPayloadInputs,
    ResponsePayloadPreparation,
)
from mindroom.response_sources import ResponseSources
from mindroom.router.relay import execute_router_relay
from mindroom.teams.formation import TeamIntent
from mindroom.thread_models import apply_root_thread_model, copy_thread_model_override
from mindroom.thread_summary.automatic import (
    maybe_generate_prompt_summary,
    maybe_generate_thread_summary,
    read_countable_thread_history,
)
from mindroom.thread_summary.schedule import (
    first_reply_reaches_first_threshold,
    should_queue_thread_summary,
    thread_summary_message_count_hint,
)
from mindroom.thread_utils import get_agents_in_thread, mentions_another_participant
from mindroom.timestamp_formatting import normalize_timestamp_ms
from mindroom.timing import (
    DispatchPipelineTiming,
    emit_elapsed_timing,
    event_timing_scope,
    get_dispatch_pipeline_timing,
)
from mindroom.timing import timing_scope as timing_scope_context
from mindroom.turn_origin import TurnIntent, TurnTrust
from mindroom.turn_policy import PreparedDispatch, ResponseAction
from mindroom.turn_record import (
    FixedReply,
    RevisionSnapshotChangedError,
    SourceDisposition,
    TurnRecord,
    canonicalize_turn_record,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence

    import nio
    import structlog

    from mindroom.bot_runtime_view import BotRuntimeView
    from mindroom.coalescing.batch import PendingEvent, PreparedTurn, TimestampFormatter
    from mindroom.command_turn_executor import CommandTurnExecutor
    from mindroom.conversation_resolver import ConversationResolver, MessageContext
    from mindroom.delivery_gateway import DeliveryGateway
    from mindroom.dispatch_handoff import DispatchEvent
    from mindroom.event_journal.views import PendingTurnView
    from mindroom.hooks.context import MessageEnvelope
    from mindroom.hooks.ingress import IngressHookRunner
    from mindroom.inbound_turn_normalizer import InboundTurnNormalizer
    from mindroom.ingress_validation import IngressValidator
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.matrix.identity import MatrixID
    from mindroom.response_lifecycle import QueuedHumanNoticeReservation
    from mindroom.response_runner import ResponseRunner
    from mindroom.response_sources import SourceFate
    from mindroom.turn_policy import DispatchPlan, TurnPolicy
    from mindroom.turn_record import SourceEventRevision
    from mindroom.turn_store import TurnStore
    from mindroom.turns.facts import IngressFacts, RunIdentity
    from mindroom.turns.interactive_selection import InteractiveSelections
    from mindroom.visible_response_reconciliation import VisibleResponseReconciler
    from mindroom.voice.visible_voice_echo import VisibleVoiceEchoLifecycle

__all__ = ["TurnDispatchDeps", "TurnDispatcher", "run_response_action"]


_PASSIVE_THREAD_SUMMARY_MAX_EVENT_AGE_MS = 3_600_000


# Ingress treats only a human's router relay as a handoff, so the router's relay of a
# task a bot account scheduled arrives as a notice and must keep its per-run settings too.
_SCHEDULED_RUN_INTENTS = frozenset({TurnIntent.SCHEDULED_FIRE, TurnIntent.ROUTER_HANDOFF, TurnIntent.ROUTER_NOTICE})
# Hook dispatches come only from managed senders, such as automations choosing a model for their prompt.
_PER_RUN_MODEL_INTENTS = _SCHEDULED_RUN_INTENTS | {TurnIntent.HOOK_DISPATCH}
_VISIBLE_AUTOMATION_ID_KEYS = {
    SCHEDULED_SOURCE_KIND: SCHEDULED_TASK_ID_KEY,
    REACTIVE_TRIGGER_SOURCE_KIND: REACTIVE_TRIGGER_ID_KEY,
    EXTERNAL_TRIGGER_SOURCE_KIND: EXTERNAL_TRIGGER_ID_KEY,
}


def _same_room_fork_parent_thread_id(
    thread_history: Sequence[ResolvedVisibleMessage],
    thread_id: str,
    *,
    room_id: str,
) -> str | None:
    """Return the parent thread ID only when ``thread_id`` is a same-room fork."""
    reference = fork_reference(thread_history, thread_id, room_id=room_id)
    if reference is None or reference.is_cross_room(room_id):
        return None
    return reference.thread_id


def _coalesced_prompt_summary_inputs(
    turn: PreparedTurn,
    thread_id: str,
    thread_history: Sequence[ResolvedVisibleMessage],
) -> tuple[str | None, tuple[str, ...]] | None:
    """Resolve ``(prompt, prompt_event_ids)`` for a coalesced first turn, or None to skip."""
    prompt_event_ids = turn.handled_turn.source_event_ids
    if _same_room_fork_parent_thread_id(thread_history, thread_id, room_id=turn.room.room_id) is not None:
        # A same-room fork's first title is its parent's, which needs no prompt, only its root.
        return None, (thread_id,)
    if turn.payload.raw_audio_fallback:
        if fork_parent_thread_id(thread_history, thread_id) is None:
            return None
        return None, (thread_id,)
    # A batch (say attachments, then the text sent with them) is titled from
    # each source's own prompt, without the coalescing wrapper. The voice flag
    # covers the whole batch, so a typed text may start with its prefix.
    source_prompts = turn.handled_turn.source_event_prompts or {}
    prompt = "\n".join(source_prompts[event_id] for event_id in prompt_event_ids if event_id in source_prompts)
    return prompt, prompt_event_ids


def _split_opening_prompt_summary_inputs(
    prepared: _PreparedTextDispatch,
    thread_id: str,
    *,
    trusted_sender_ids: Collection[str],
) -> tuple[str, tuple[str, ...]] | None:
    """Reconstruct the unanswered opening when the answering turn does not include the root."""
    turn, context = prepared.turn, prepared.dispatch.context
    if turn.facts.sender_is_managed or turn.payload.raw_audio_fallback:
        return None
    history = context.thread_history
    if (
        is_thread_history_degraded(history)
        or (
            isinstance(history, ThreadHistoryResult)
            and (
                not history.is_full_history
                # A post-gap thread walk cannot certify that cached opening text still exists.
                or history.diagnostics.get(THREAD_HISTORY_ROOM_RECOVERY_TRUNCATED_DIAGNOSTIC) is True
            )
        )
        or fork_parent_thread_id(history, thread_id) is not None
    ):
        return None
    root_index = next(
        (i for i, m in enumerate(history) if m.event_id == thread_id and m.room_id in (None, turn.room.room_id)),
        None,
    )
    if root_index is None:
        return None
    own_history = [
        m
        for m in history[root_index:]
        if not (m.sender in trusted_sender_ids and any(key in m.content for key in NON_TURN_META_NOTICE_CONTENT_KEYS))
    ]
    if any(
        THREAD_SUMMARY_CONTENT_KEY in m.content
        or m.event_id in context.command_event_ids
        or m.latest_event_id != m.event_id
        or m.sender != turn.facts.physical_sender
        for m in own_history
    ):
        return None

    current_ids = turn.handled_turn.source_event_ids if turn.handled_turn.is_coalesced else (turn.event.event_id,)
    current_id_set = set(current_ids)
    # The dispatch snapshot may not contain the current turn. Either way, the server reread verifies the exact set.
    split = next((i for i, m in enumerate(own_history) if m.event_id in current_id_set), len(own_history))
    earlier = own_history[:split]
    if (
        not earlier
        or earlier[0].event_id != thread_id
        or any(m.event_id not in current_id_set for m in own_history[split:])
    ):
        return None

    prompt_parts = [m.body for m in earlier if m.body]
    if turn.handled_turn.is_coalesced:
        source_prompts = turn.handled_turn.source_event_prompts or {}
        prompt_parts.extend(source_prompts[event_id] for event_id in current_ids if event_id in source_prompts)
    else:
        body = turn.event.body
        prompt_parts.append(body.removeprefix(VOICE_PREFIX) if turn.payload.voice_transcript else body)
    prompt = "\n".join(prompt_parts)
    all_prompt_event_ids = (*(m.event_id for m in earlier), *current_ids)
    return (prompt, all_prompt_event_ids) if prompt.strip() else None


def _apply_root_thread_model(
    deps: TurnDispatchDeps,
    turn: PreparedTurn,
    thread_id: str | None,
    thread_history: Sequence[ResolvedVisibleMessage],
) -> None:
    """Seed the opening pick before inheriting any remaining fork models."""
    choice = turn.thread_model_choice
    if choice is None:
        return
    config, paths = deps.runtime.config, deps.runtime_paths
    entity = entity_identity_registry(config, paths).current_entity_name_for_user_id(choice.runtime_user_id)
    if entity is None:
        return  # The pick is for another runtime.
    client = deps.runtime.orchestrator.running_entity_client(entity)
    reason = None
    if client is None or (client.user_id, client.device_id) != (choice.runtime_user_id, choice.runtime_device_id):
        reason = "other_runtime_device"
    elif turn.command is not None or turn.facts.sender_is_managed or turn.facts.acts_for_requester:
        reason = "not_direct_opening_prompt"
    elif choice.model not in config.models:
        reason = "unknown_model"
    if reason is not None or thread_id is None or thread_id not in turn.handled_turn.source_event_ids:
        deps.logger.info("Ignoring root thread model choice", thread_id=thread_id, reason=reason or "not_opening_turn")
        return
    # Use the same sender rule as `!model`, including reply-authorized bridge accounts.
    names = addressable_responder_names(
        turn.facts.run_requester_id,
        turn.room.room_id,
        config,
        paths,
        deps.runtime.agent_reply_memberships,
    )
    if not names:
        deps.logger.info("Ignoring root thread model choice", thread_id=thread_id, reason="no_addressable_responder")
        return
    root = (turn.handled_turn.source_event_metadata or {}).get(thread_id)
    timestamp_ms = turn.event.server_timestamp if turn.event.event_id == thread_id else None
    apply_root_thread_model(
        paths,
        thread_id=thread_id,
        root_timestamp_ms=timestamp_ms if root is None else root.timestamp_ms,
        model_name=choice.model,
        entity_names=names,
        parent_thread_id=_same_room_fork_parent_thread_id(thread_history, thread_id, room_id=turn.room.room_id),
    )


def _inherit_fork_thread_models(
    deps: TurnDispatchDeps,
    turn: PreparedTurn,
    thread_id: str | None,
    thread_history: Sequence[ResolvedVisibleMessage],
) -> None:
    """Give a fork's first turn a snapshot of its parent thread's models, before any model of the turn resolves."""
    if thread_id is None or thread_id not in turn.handled_turn.source_event_ids:
        return
    parent_thread_id = _same_room_fork_parent_thread_id(thread_history, thread_id, room_id=turn.room.room_id)
    if parent_thread_id is None:
        return
    try:
        copy_thread_model_override(deps.runtime_paths, parent_thread_id, thread_id)
    except Exception:
        deps.logger.exception("Fork thread model inheritance failed", parent_thread_id=parent_thread_id)


def _scheduled_model_for_dispatch(event: DispatchEvent, origin_intent: TurnIntent) -> str | None:
    """Accept a per-run model only from trusted scheduled fires, hook dispatches, or the router's relays of them."""
    if origin_intent not in _PER_RUN_MODEL_INTENTS:
        return None
    content = event.source.get("content") if isinstance(event.source, dict) else None
    if not isinstance(content, dict):
        return None
    model = content.get(SCHEDULED_MODEL_KEY)
    return model if isinstance(model, str) and model else None


def _scheduled_history_budget_for_dispatch(
    event: DispatchEvent,
    origin_intent: TurnIntent,
) -> ScheduledHistoryBudget | None:
    """Return the trusted history budget and prompt source for one scheduled dispatch."""
    if origin_intent not in _SCHEDULED_RUN_INTENTS:
        return None
    content = event.source.get("content") if isinstance(event.source, dict) else None
    if not isinstance(content, dict):
        return None
    history_limit = scheduled_history_limit_from_content(content)
    if history_limit is None:
        return None
    source_event_id = (
        event.event_id
        if origin_intent is TurnIntent.SCHEDULED_FIRE
        else EventInfo.from_event(event.source).reply_to_event_id
    )
    if source_event_id is None:
        return None
    return ScheduledHistoryBudget(limit=history_limit, source_event_id=source_event_id)


def _silent_run_source(
    event: DispatchEvent,
    dispatch: PreparedDispatch,
    source_event_ids: tuple[str, ...],
    route_ids: tuple[str, ...],
) -> dict[str, str] | None:
    """Attribute a silent wake or a single trusted direct wake eligible to report nothing."""
    origin = dispatch.envelope.origin
    content = event.source.get("content", {})
    if origin.silent:
        schedule = content.get(SILENT_SCHEDULE_RUN_CONTENT_KEY)
        if not isinstance(schedule, dict):
            return None
        task_id, description = schedule.get("task_id"), schedule.get("description")
        if not isinstance(task_id, str) or not task_id.strip():
            return None
        source = {"task_id": task_id, "trigger_event_id": route_ids[-1] if route_ids else event.event_id}
        if isinstance(description, str) and description:
            source["description"] = description[:200]
        thread_id = dispatch.target.source_thread_id
    else:
        if (
            origin.trust is not TurnTrust.TRUSTED_INTERNAL
            or origin.acts_for_requester
            or route_ids
            or source_event_ids != (event.event_id,)
        ):
            return None
        if origin.intent is TurnIntent.HOOK_DISPATCH:
            # Only a startup wake qualifies; other hook dispatches can carry real user messages.
            _, event_name = split_hook_source(dispatch.envelope.hook_source)
            if event_name != EVENT_BOT_READY:
                return None
            task_id = event.event_id
        elif id_key := _VISIBLE_AUTOMATION_ID_KEYS.get(origin.source_kind):
            task_id = content.get(id_key)
        else:
            return None
        source = {
            "task_id": task_id if isinstance(task_id, str) and task_id.strip() else event.event_id,
            "trigger_event_id": event.event_id,
        }
        thread_id = dispatch.target.resolved_thread_id
    if thread_id is not None:
        source["thread_id"] = thread_id
    return source


@dataclass(frozen=True)
class _PreparedTextDispatch:
    turn: PreparedTurn
    handled_turn: TurnRecord
    dispatch: PreparedDispatch
    dispatch_started_at: float


@dataclass(frozen=True)
class _PendingResponse:
    prepared: _PreparedTextDispatch
    action: ResponseAction
    payload_inputs: DispatchPayloadInputs
    handled_turn: TurnRecord
    publish_voice: Callable[[], Awaitable[None]] | None


class _ReplanQueuedTurnError(RevisionSnapshotChangedError):
    """Only an explicit pre-effect check may restart planning, never an executor failure."""


def _queued_edit_ids(turn: PreparedTurn) -> tuple[str, ...]:
    """A route resolves its own revisions at the responder."""
    if turn.facts.routed_event_ids:
        return ()
    return tuple(revision_id for _, revision_id in (turn.handled_turn.source_event_revisions or {}).values())


def _attachment_parts(prepared: _PreparedTextDispatch) -> tuple[list[str], list[str], dict[str, Any]]:
    turn = prepared.turn
    payload_metadata = turn.payload
    message_attachment_ids = (
        list(payload_metadata.attachment_ids)
        if payload_metadata.attachment_ids is not None
        else parse_attachment_ids_from_event_source(turn.event.source)
    )
    trusted_attachment_ids = (
        list(payload_metadata.attachment_ids) if payload_metadata.attachment_ids is not None else []
    )
    extra_content: dict[str, Any] = {}
    if message_attachment_ids:
        extra_content[ATTACHMENT_IDS_KEY] = message_attachment_ids
    if payload_metadata.original_sender is not None:
        extra_content[ORIGINAL_SENDER_KEY] = payload_metadata.original_sender
    if payload_metadata.raw_audio_fallback:
        extra_content[VOICE_RAW_AUDIO_FALLBACK_KEY] = True
    if payload_metadata.voice_transcript:
        extra_content[VOICE_TRANSCRIPT_KEY] = True
    if turn.media_events and ORIGINAL_SENDER_KEY not in extra_content:
        extra_content[ORIGINAL_SENDER_KEY] = turn.facts.run_requester_id
    if prepared.dispatch.scheduled_history_budget is not None:
        extra_content[SCHEDULED_HISTORY_LIMIT_KEY] = prepared.dispatch.scheduled_history_budget.limit
    if prepared.dispatch.scheduled_model is not None:
        extra_content[SCHEDULED_MODEL_KEY] = prepared.dispatch.scheduled_model
    return message_attachment_ids, trusted_attachment_ids, extra_content


def _release_notices(notices: Sequence[QueuedHumanNoticeReservation]) -> None:
    for notice in notices:
        notice.release()


async def run_response_action(
    runner: ResponseRunner,
    request: ResponseRequest,
    action: ResponseAction,
) -> SourceFate:
    """Run the selected fixed, team, or individual response through its reply lifecycle."""
    if action.kind == "reject":
        assert action.rejection_message is not None
        return await runner.deliver_fixed_reply(request, FixedReply(action.rejection_message))
    if action.kind != "team":
        return await runner.generate_response(request)
    assert action.form_team is not None
    mode = action.form_team.mode
    assert mode is not None
    return await runner.generate_team_response_helper(
        request,
        member_names=action.form_team.eligible_member_names,
        team_mode=mode.value,
    )


@dataclass(frozen=True)
class TurnDispatchDeps:
    """Collaborators needed to dispatch a turn after the coalescing gate."""

    runtime: BotRuntimeView
    logger: structlog.stdlib.BoundLogger
    runtime_paths: RuntimePaths
    agent_name: str
    matrix_id: MatrixID
    pending_turns: PendingTurnView
    resolver: ConversationResolver
    normalizer: InboundTurnNormalizer
    command_executor: CommandTurnExecutor
    turn_policy: TurnPolicy
    ingress_hook_runner: IngressHookRunner
    response_runner: ResponseRunner
    delivery_gateway: DeliveryGateway
    turn_store: TurnStore
    ingress: IngressValidator
    visible_responses: VisibleResponseReconciler
    retry_dispatch_sources: Callable[[str, tuple[str, ...]], None]
    selections: InteractiveSelections
    visible_voice_echo: VisibleVoiceEchoLifecycle
    refresh_queued_revisions: Callable[[Sequence[PendingEvent]], Awaitable[bool]]
    timestamp_formatter: TimestampFormatter | None = None


@dataclass
class TurnDispatcher:
    """Own one turn from the coalescing gate's exit to its recorded outcome."""

    deps: TurnDispatchDeps

    def _client(self) -> nio.AsyncClient:
        client = self.deps.runtime.client
        if client is None:
            msg = "Matrix client is not ready for turn execution"
            raise RuntimeError(msg)
        return client

    async def handle_prepared_turn(self, turn: PreparedTurn) -> None:
        """Dispatch one logical turn emitted directly by the coalescing gate.

        Disarm held-back follow-ups at gate exit so they cannot interrupt this turn.
        Keep this turn's notices through pre-lock preparation until a detached
        response task takes ownership, or close them on early exit.
        """
        if await self.deps.selections.dispatch_selection_turn(turn):
            _release_notices(turn.notices)
            return
        for notice in turn.queued_follow_up_notices:
            notice.disarm()
        detached = False

        def detach_notices() -> None:
            nonlocal detached
            turn.detach_notices()
            detached = True

        try:
            timing_scope = event_timing_scope(turn.event.event_id)
            dispatch_timing = get_dispatch_pipeline_timing(turn.event.source)
            if dispatch_timing is not None:
                dispatch_timing.mark("gate_exit")
            async with self.deps.resolver.turn_lookup_scope():
                dispatch_start = time.monotonic()
                if not await self.dispatch_turn(replace(turn, detach_notices=detach_notices)):
                    # Their callbacks deferred these sources to the gate, so they go back to the journal, whose ingress
                    # decides them one by one.
                    self.deps.retry_dispatch_sources(turn.room.room_id, turn.handled_turn.source_event_ids)
                emit_elapsed_timing(
                    "coalescing.handle_turn.dispatch_text_message",
                    dispatch_start,
                    source_event_count=len(turn.handled_turn.source_event_ids),
                    timing_scope=timing_scope,
                )
        finally:
            if not detached:
                _release_notices(turn.notices)

    async def dispatch_turn(self, turn: PreparedTurn) -> bool:
        """Run the normal text or command dispatch pipeline for a prepared turn.

        The turn's per-event claims become one claim on the whole turn, which this
        dispatch owns until a response task takes it. ``turn.notices`` stay held
        across pre-lock preparation until a detached response task takes ownership,
        and are released on early exit or failure.
        A command that bypassed the coalescing gate arrives here too, under the
        claim its ingress handed over.
        Returns False when the claims cannot cover the turn, because another live
        owner shares an event or a completed turn answered an alias; the caller
        still owns the sources then.
        """
        with ExitStack() as owner:
            owner.callback(_release_notices, turn.notices)
            owner.callback(turn.detach_notices)
            claim = await self.deps.turn_store.merge_claims(turn.claims, turn.handled_turn)
            if claim is None:
                return False
            owner.callback(claim.release)
            await self._plan_response(replace(turn, claims=(claim,)), owner)
            return True

    async def resume_command(self, turn: PreparedTurn) -> bool:
        """Finish a command that already started here, under the claim and authorization ``dispatch_turn`` requires.

        Its checkpoint stands in for its text, which a withdrawal may have removed: no hook, election or command runs.
        Every started command saved its owner first, so one saved for nobody or another bot settles unanswered.
        """
        requester_id = turn.facts.run_requester_id
        claim = await self.deps.turn_store.merge_claims(turn.claims, turn.handled_turn)
        if claim is None:
            return False
        try:
            async with self.deps.ingress.admitted_reply_decision(
                requester_id,
                turn.room.room_id,
                unanswered=turn.handled_turn.source_event_ids,
                or_desktop_disconnect=self._desktop_disconnect_admission(turn),
            ) as allowed:
                if not allowed:
                    return True
                if await self.deps.turn_policy.saved_command_is_mine(turn.room, requester_id, turn.event.event_id):
                    await self.deps.command_executor.resume(turn.event.event_id)
                else:
                    await self.deps.visible_responses.settle_source_events_ignored(turn.handled_turn)
        finally:
            claim.release()
        return True

    async def _check_queued_revisions(self, turn: PreparedTurn) -> None:
        """Require a current snapshot of the queued edits this turn answers."""
        selected = _queued_edit_ids(turn)
        sources = turn.handled_turn.source_event_revisions or {}
        if selected and await self.deps.turn_store.redacted_event_ids(turn.room.room_id, (*sources, *selected)):
            msg = "Queued revision withdrawn before dispatch"
            raise _ReplanQueuedTurnError(msg)

    async def _refresh_turn(self, turn: PreparedTurn, error: RevisionSnapshotChangedError) -> PreparedTurn | None:
        """Rebuild this same group, never surrendering a source to individual intake."""
        if not _queued_edit_ids(turn) or not await self.deps.refresh_queued_revisions(turn.pending_events):
            raise error
        events = [event for event in turn.pending_events if not event.retired]
        if not events:
            return None
        if turn.handled_turn.is_coalesced and len(events) == 1:
            events[0].facts = replace(events[0].facts, suppress_command=True)
        refreshed = build_prepared_turn(
            turn.coalescing_key,
            events,
            queues_other_run=turn.queues_other_run,
            timestamp_formatter=self.deps.timestamp_formatter,
        )
        # The old per-event claims are dead. The merged claim and reservations belong to
        # dispatch, even after the inbox detached them from the original gate entries.
        return replace(
            refreshed,
            claims=turn.claims,
            notices=turn.notices,
            detach_notices=turn.detach_notices,
            active_follow_up=turn.active_follow_up,
            stopped_reply=turn.stopped_reply or any(notice.stopped_reply for notice in turn.notices),
        )

    async def _plan_response(self, turn: PreparedTurn, owner: ExitStack | None = None) -> _PendingResponse | None:
        """Hand off under the admission fence, or return a new plan to the inbox task that already owns it."""
        while True:
            try:
                return await self._dispatch_claimed_text_turn(turn, owner)
            except _ReplanQueuedTurnError as error:
                refreshed = await self._refresh_turn(turn, error)
                if refreshed is None:
                    return None
                turn = refreshed

    async def _dispatch_claimed_text_turn(self, turn: PreparedTurn, owner: ExitStack | None) -> _PendingResponse | None:
        """Prepare this snapshot under the merged claim, returning any response to hand off."""
        timing_scope_token = None
        try:
            routed = await self._with_routed_text(turn)
            dispatch_timing = get_dispatch_pipeline_timing(turn.event.source)
            prepared = (
                None if routed is None else await self._prepare_text_dispatch(routed, dispatch_timing=dispatch_timing)
            )
            if prepared is None:
                return None
            turn = prepared.turn
            timing_scope_token = timing_scope_context.set(event_timing_scope(turn.event.event_id))
            async with self.deps.ingress.admitted_reply_decision(
                turn.facts.run_requester_id,
                turn.room.room_id,
                unanswered=prepared.handled_turn.source_event_ids,
                # A steward that only routes this requester's messages runs no command of theirs.
                or_routed=turn.command is None,
                or_desktop_disconnect=self._desktop_disconnect_admission(turn),
            ) as allowed:
                if not allowed:
                    return None
                if await self._blocked_before_plan(prepared):
                    return None
                if dispatch_timing is not None:
                    dispatch_timing.mark("dispatch_plan_start")
                plan = await self.deps.turn_policy.plan_turn(
                    turn.room,
                    prepared.dispatch,
                    has_active_response_for_target=self.deps.response_runner.lifecycle_coordinator.has_active_response_for_target,
                )
                if dispatch_timing is not None:
                    dispatch_timing.mark("dispatch_plan_ready")
                await self._check_queued_revisions(turn)
                action = plan.response_action
                disposition = prepared.handled_turn.disposition_for()
                if (
                    not turn.facts.routed_event_ids
                    and action is not None
                    and action.kind in {"individual", "team"}
                    and (disposition is None or disposition.fixed_reply is None)
                ):
                    self._queue_prompt_summary(prepared, action)
                response = await self._apply_turn_plan(prepared, plan)
                if response is not None and owner is not None:
                    await self._handoff_pending_response(response, owner)
                return response
        finally:
            if timing_scope_token is not None:
                timing_scope_context.reset(timing_scope_token)

    @with_ai_policy_scope(
        lambda *, self, _action, **_: entity_ai_policy_scope(
            self.deps.runtime.config,
            self.deps.agent_name,
            _action.form_team.eligible_member_names if _action.form_team is not None else (),
        ),
    )
    def _queue_prompt_summary(self, prepared: _PreparedTextDispatch, _action: ResponseAction) -> None:
        """Start a new thread's title once selected to respond, before execution can block."""
        turn = prepared.turn
        thread_id = prepared.dispatch.target.resolved_thread_id
        if (
            thread_id is None
            or _queued_edit_ids(turn)
            or prepared.dispatch.envelope.origin.restrictions.no_tools
            or not first_reply_reaches_first_threshold(self.deps.runtime.config)
        ):
            return
        prompt: str | None
        prompt_event_ids = (
            turn.handled_turn.source_event_ids if turn.handled_turn.is_coalesced else (turn.event.event_id,)
        )
        routed_event_ids = turn.facts.routed_event_ids
        if routed_event_ids:
            unreadable = turn.payload.raw_audio_fallback or turn.event.source["content"].get(ROUTE_TOO_LARGE_KEY)
            if thread_id not in routed_event_ids or unreadable or turn.payload.voice_transcript:
                return
            # The person's messages are titled as the thread shows them.
            prompt = None
            prompt_event_ids = routed_event_ids
        elif thread_id not in prompt_event_ids:
            split = _split_opening_prompt_summary_inputs(
                prepared,
                thread_id,
                trusted_sender_ids=current_internal_sender_ids(self.deps.runtime.config, self.deps.runtime_paths),
            )
            if split is None:
                return
            prompt, prompt_event_ids = split
        elif turn.handled_turn.is_coalesced:
            coalesced = _coalesced_prompt_summary_inputs(turn, thread_id, prepared.dispatch.context.thread_history)
            if coalesced is None:
                return
            prompt, prompt_event_ids = coalesced
        elif turn.payload.raw_audio_fallback:
            return
        else:
            # A single-event turn has no coalescing wrapper or reply enrichment;
            # voice normalization has already replaced the audio filename with text.
            prompt = turn.event.body
            if turn.payload.voice_transcript:
                prompt = prompt.removeprefix(VOICE_PREFIX)
        create_background_task(
            maybe_generate_prompt_summary(
                self._client(),
                turn.room.room_id,
                thread_id,
                self.deps.runtime.config,
                self.deps.runtime_paths,
                prompt_event_ids=prompt_event_ids,
                prompt=prompt,
                prompt_as_shown=bool(routed_event_ids),
                conversation_reader=self.deps.resolver.deps.conversation_reader,
                entity_name=self.deps.agent_name,
                membership_index=self.deps.runtime.agent_reply_memberships,
                requester_id=turn.facts.run_requester_id,
            ),
            name=f"prompt_summary_{turn.room.room_id}_{thread_id}",
            owner=self.deps.runtime,
        )

    async def _maybe_queue_passive_thread_summary(
        self,
        prepared: _PreparedTextDispatch,
        *,
        after_route: bool = False,
    ) -> None:
        """Title a live Matrix thread reply when the room steward has nobody to answer it."""
        turn, dispatch = prepared.turn, prepared.dispatch
        room, event = turn.room, turn.event
        room_id = room.room_id
        config, paths = self.deps.runtime.config, self.deps.runtime_paths
        policy = self.deps.turn_policy
        if (
            not config.defaults.thread_summary_passive
            or dispatch.envelope.origin.restrictions.no_tools
            or not policy.is_room_steward(room_id)
            or turn.command is not None
            or (
                (disposition := prepared.handled_turn.disposition_for()) is not None
                and disposition.fixed_reply is not None
            )
            or turn.facts.sender_is_managed
            or turn.facts.routed_event_ids
            or dispatch.context.mentioned_agents
        ):
            return
        event_info = EventInfo.from_event(event.source)
        thread_id = event_info.thread_id
        timestamp_ms = normalize_timestamp_ms(event.server_timestamp)
        if (
            not event_info.is_thread
            or thread_id is None
            or thread_id == event.event_id
            or (
                timestamp_ms is not None
                and time.time() * 1000 - timestamp_ms > _PASSIVE_THREAD_SUMMARY_MAX_EVENT_AGE_MS
            )
        ):
            return

        # A successful handoff also returns None, but records its sources as answered.
        source_ids = prepared.handled_turn.source_event_ids
        # An active reply may belong to a different requester, so check before looking up candidates.
        if (after_route and await self.deps.turn_store.handled_among(room_id, source_ids)) or any(
            thread_id in bot.active_thread_ids_for_room(room_id)
            for name, bot in self.deps.runtime.orchestrator.agent_bots.items()
            if name != ROUTER_AGENT_NAME
        ):
            return
        try:
            available_responders = await policy.responder_candidates_for_room(room, dispatch.requester_user_id)
        except ReplyMembershipPendingError:
            return  # Unknown membership does not mean nobody will answer.
        if available_responders and config.get_room_reply_mode(paths, room_id) != "mentions":
            return

        reader = self.deps.resolver.deps.conversation_reader
        history = dispatch.context.thread_history if dispatch.target.source_thread_id == thread_id else None
        if available_responders and history is None:
            # Room-level dispatch context cannot prove who has replied in a native thread.
            history = await read_countable_thread_history(reader, room_id, thread_id)
        if available_responders and (history is None or get_agents_in_thread(history, config, paths, room_id=room_id)):
            return

        count_hint = None
        if history is not None:
            trusted_sender_ids = current_internal_sender_ids(config, paths)
            count_hint = max(0, thread_summary_message_count_hint(history, trusted_sender_ids=trusted_sender_ids) - 1)
        if should_queue_thread_summary(room_id, thread_id, config, paths, message_count_hint=count_hint):
            create_background_task(
                maybe_generate_thread_summary(
                    self._client(),
                    room_id,
                    thread_id,
                    config,
                    paths,
                    conversation_reader=reader,
                    entity_name=self.deps.agent_name,
                    membership_index=self.deps.runtime.agent_reply_memberships,
                    delivered_response=None,
                ),
                name=f"passive_thread_summary_{room_id}_{thread_id}",
                owner=self.deps.runtime,
            )

    async def _with_routed_text(self, turn: PreparedTurn) -> PreparedTurn | None:
        """Return a routed turn with its steward's prompt, the route's text or its long-text file's, or None while unread."""
        if not turn.facts.routed_event_ids:
            return turn
        content, body = turn.event.source["content"], turn.event.body
        if prompt_file := content.get(ROUTE_PROMPT_FILE_KEY):
            content = await self.deps.normalizer.long_text_content(prompt_file)
            body = content.get("body")
        if not body:
            self.deps.logger.warning("Cannot read a route's prompt; its turn waits", event_id=turn.event.event_id)
            return None
        structured = content.get(ROUTE_PROMPT_STRUCTURED_KEY) is True
        record = turn.handled_turn
        if prompt_file and record.source_event_ids == (turn.event.event_id,) and len(turn.facts.routed_event_ids) == 1:
            # Keep the full prompt only if redacting its one original can scrub all of it.
            record = canonicalize_turn_record(record, source_event_prompts={turn.event.event_id: body})
        return replace(
            turn,
            event=replace(turn.event, body=body),
            handled_turn=record,
            current_prompt_is_structured=structured,
        )

    async def _prepare_text_dispatch(
        self,
        turn: PreparedTurn,
        *,
        dispatch_timing: DispatchPipelineTiming | None,
    ) -> _PreparedTextDispatch | None:
        if dispatch_timing is not None:
            dispatch_timing.mark("dispatch_start")
        dispatch_started_at = time.monotonic()
        if dispatch_timing is not None:
            dispatch_timing.mark("dispatch_prepare_start")
        prepared = await self._prepare_dispatch(turn)
        if dispatch_timing is not None:
            dispatch_timing.mark("dispatch_prepare_ready")
        if prepared is None:
            return None
        return _PreparedTextDispatch(
            turn=turn,
            # The turn record already carries each source's discovery alias, such as the human message a router
            # relayed, so edits and redactions of that message reach this responder's persisted runs.
            handled_turn=canonicalize_turn_record(
                turn.handled_turn,
                requester_id=prepared.requester_user_id,
            ),
            dispatch=prepared,
            dispatch_started_at=dispatch_started_at,
        )

    async def _blocked_before_plan(self, prepared: _PreparedTextDispatch) -> bool:
        room = prepared.turn.room
        requester_user_id = prepared.turn.facts.run_requester_id
        event = prepared.turn.event
        visible_responses = self.deps.visible_responses
        if prepared.turn.command is not None:
            await self._check_queued_revisions(prepared.turn)
            facts = prepared.turn.facts
            command_owned = await self.deps.command_executor.execute_if_owned(
                room=room,
                event=event,
                requester_user_id=requester_user_id,
                acts_for_requester=facts.acts_for_requester,
                contact_owner_substituted=facts.contact_owner_substituted,
                has_turn_restrictions=facts.restrictions.is_restricted,
                command=prepared.turn.command,
                plugins=facts.command_plugins,
                dispatch=prepared.dispatch,
                handled_turn=prepared.handled_turn,
            )
            if not command_owned:
                await visible_responses.settle_source_events_ignored(prepared.handled_turn)
            return True

        may_be_superseded = (
            prepared.dispatch.envelope.origin.may_be_superseded_by_newer_requester_turn
            and prepared.handled_turn.sources_all_from_requester(requester_user_id)
            # A pending later prompt is not a replacement for an interrupted reply.
            and not self.deps.response_runner.lifecycle_coordinator.continues_interrupted_reply(
                prepared.dispatch.target.lifecycle_key,
                prepared.handled_turn.source_event_ids,
            )
            # A later prompt cannot stand in for an authored goal change before admission applies it.
            and prepared.dispatch.source_disposition not in {SourceDisposition.GOAL, SourceDisposition.GOAL_RESUME}
            # A later turn's history shows a voice message only as a file: its transcript is posted,
            # and read, only by the turn that answers it.
            and not (prepared.turn.payload.voice_transcript or prepared.turn.payload.raw_audio_fallback)
            # While another run still waits in the queue, whether another
            # requester's follow-ups, an entity's reply written for this
            # requester, or this requester's message for another participant, a
            # newer message from this requester may only be answered after it, so
            # letting it absorb this turn would answer out of receipt order or not at all.
            # The guards below judge whom a message addresses themselves, but only the
            # queue sees an edit that readdresses a queued message after their history was read.
            and not prepared.turn.queues_other_run(prepared.turn.facts.run_identity)
        )
        thread_history = prepared.dispatch.context.thread_history
        thread_id = prepared.dispatch.target.resolved_thread_id
        if is_thread_history_degraded(thread_history):
            # Thread history degraded, so only pending journal events can prove a newer message.
            newer_turn_found = await has_newer_unresponded_journal_thread_event(
                room_id=room.room_id,
                event=event,
                run_identity=prepared.turn.facts.run_identity,
                thread_id=thread_id,
                may_be_superseded_by_newer_requester_turn=may_be_superseded,
                pending_turns=self.deps.pending_turns,
                classify=partial(self.deps.ingress.classify_source, room_id=room.room_id),
                is_handled=partial(self.deps.turn_store.handled_among, room.room_id),
                for_another_participant=partial(self._for_another_participant, room),
                has_command_claim=partial(self.deps.turn_policy.has_command_claim, room.room_id),
                logger=self.deps.logger,
            )
            if may_be_superseded and not newer_turn_found:
                self.deps.logger.warning(
                    "Thread replay guard degraded; proceeding without negative newer-message proof",
                    event_id=event.event_id,
                    room_id=room.room_id,
                    thread_id=thread_id,
                    thread_read_degraded=True,
                )
        else:
            newer_turn_found = await self._has_newer_unresponded_in_thread(
                room,
                event,
                prepared.turn.facts.run_identity,
                thread_history,
                may_be_superseded_by_newer_requester_turn=may_be_superseded,
            )
        if newer_turn_found:
            await self._check_queued_revisions(prepared.turn)
        if newer_turn_found and await visible_responses.settle_superseded_turn(prepared.handled_turn):
            self.deps.logger.info(
                "Skipping older message — a newer message from same sender in thread superseded it",
                skipped_event_id=event.event_id,
                thread_id=thread_id,
            )
            return True
        return False

    async def _apply_turn_plan(self, prepared: _PreparedTextDispatch, plan: DispatchPlan) -> _PendingResponse | None:
        room = prepared.turn.room
        visible_responses = self.deps.visible_responses
        if plan.kind == "ignore":
            await visible_responses.settle_source_events_ignored(prepared.handled_turn)
            await self._maybe_queue_passive_thread_summary(prepared)
            return None
        message_attachment_ids, trusted_attachment_ids, route_extra_content = _attachment_parts(prepared)
        if plan.kind == "route":
            local_action = await self._execute_route_plan(prepared, route_extra_content or None)
            if local_action is None:
                await self._maybe_queue_passive_thread_summary(prepared, after_route=True)
                return None
            response_action = local_action
        else:
            assert plan.response_action is not None
            response_action = plan.response_action
        if prepared.turn.facts.routed_event_ids and prepared.turn.event.source["content"].get(ROUTE_TOO_LARGE_KEY):
            # The turn is too long to read: no model is asked.
            response_action = ResponseAction(kind="reject", rejection_message=ROUTE_TOO_LARGE_NOTICE)
        # Orderly shutdown has closed task ownership, so no response is planned after it.
        if self.deps.runtime.phase is RunPhase.SHUTTING_DOWN:
            raise ResponseAdmissionRefusedError
        # Keep a configured team's scope even if its execution action rejects because a member is unavailable.
        response_history_scope = (
            self.deps.turn_store.response_history_scope(
                response_action,
                requester_user_id=prepared.dispatch.requester_user_id,
            )
            if response_action.kind in {"individual", "team"}
            else None
        )
        response_action = self.deps.turn_policy.effective_response_action(response_action)
        disposition = prepared.handled_turn.disposition_for()
        fixed = response_action.kind == "reject" or (disposition is not None and disposition.fixed_reply is not None)
        if plan.kind == "route" and not fixed:
            self._queue_prompt_summary(prepared, response_action)

        payload_inputs = DispatchPayloadInputs(
            message_attachment_ids=tuple(message_attachment_ids),
            trusted_attachment_ids=tuple(trusted_attachment_ids),
            media_events=prepared.turn.media_events,
            raw_audio_fallback=prepared.turn.payload.raw_audio_fallback is True,
            voice_transcript=prepared.turn.payload.voice_transcript is True,
        )
        routed_media = (
            prepared.turn.event.source.get(ROUTE_HAS_MEDIA_KEY) if prepared.turn.facts.router_relay else False
        )
        has_media = payload_inputs.has_media or payload_inputs.voice_transcript
        handled_turn = self.deps.turn_store.attach_response_context(
            prepared.handled_turn,
            history_scope=response_history_scope,
            conversation_target=prepared.dispatch.target,
            has_media=True if has_media else routed_media if isinstance(routed_media, bool) else None,
        )
        pending_turn = await self.deps.turn_store.record_pending_turn(handled_turn)
        if pending_turn is None or await visible_responses.settle_deleted_sources(pending_turn, room_id=room.room_id):
            return None
        routed = bool(prepared.turn.facts.routed_event_ids)
        publish_voice = None
        if payload_inputs.voice_transcript and (not fixed or routed) and response_action.kind != "reject":
            publish_voice = partial(self._publish_voice_transcripts, prepared, pending_turn.record)
            # Direct transcript failures belong to the gate, before the inbox takes the claim.
            if not routed and response_action.participation is None:
                await self._check_queued_revisions(prepared.turn)
                await publish_voice()
        return _PendingResponse(prepared, response_action, payload_inputs, pending_turn.record, publish_voice)

    async def _run_pending_response(
        self,
        response: _PendingResponse,
        handed_off: asyncio.Event,
    ) -> None:
        """An admission rejection changes the plan, not the inbox task or its claim."""
        while True:
            try:
                await self._run_response_attempt(response, handed_off)
            except RevisionSnapshotChangedError as error:
                if handed_off.is_set():
                    raise
                turn = await self._refresh_turn(response.prepared.turn, error)
                if turn is None or (replanned := await self._plan_response(turn)) is None:
                    return
                response = replanned
            else:
                return

    async def _run_response_attempt(self, response: _PendingResponse, handed_off: asyncio.Event) -> None:
        prepared, response_action = response.prepared, response.action
        payload_inputs, handled_turn = response.payload_inputs, response.handled_turn
        turn = prepared.turn
        routed = bool(turn.facts.routed_event_ids)

        async def on_model_response_selected() -> None:
            # Adaptive replies echo on approval. Other routed replies wait for the locked revision.
            self._queue_prompt_summary(prepared, response_action)
            if response_action.participation is None and response.publish_voice is not None:
                await response.publish_voice()

        # Room-scope roots share a batching lane, not necessarily a conversation.
        # Once queued on their thread lock, let other roots proceed. A lane for one
        # conversation still waits for lock acquisition before planning its next turn.
        handoff_on_reservation = (
            turn.coalescing_key.thread_id is None
            and prepared.dispatch.target.resolved_thread_id is not None
            and not _queued_edit_ids(turn)
        )
        (claim,) = turn.claims

        def lifecycle_reserved() -> None:
            claim.finish_replay_preparation()
            if handoff_on_reservation:
                handed_off.set()

        await self._execute_response_action(
            turn.room,
            turn.event,
            prepared.dispatch,
            response_action,
            payload_inputs,
            dispatch_started_at=prepared.dispatch_started_at,
            handled_turn=handled_turn,
            source_event_revisions=turn.handled_turn.source_event_revisions,
            matrix_run_metadata=self.deps.turn_store.build_run_metadata(handled_turn),
            on_lifecycle_reserved=lifecycle_reserved if handoff_on_reservation or claim.replay_preparations else None,
            on_lifecycle_lock_acquired=None if handoff_on_reservation else handed_off.set,
            on_participation_approved=response.publish_voice if response_action.participation is not None else None,
            human_route=turn.facts.human_route,
            mention_names=turn.facts.mention_names,
            on_model_response_selected=on_model_response_selected
            if routed and response_action.kind in {"individual", "team"}
            else None,
            notices=turn.notices,
            queued_edit_ids=_queued_edit_ids(turn),
        )

    async def _handoff_pending_response(self, response: _PendingResponse, owner: ExitStack) -> None:
        """Transfer the stored group's claim and notices once, even across a locked replan."""
        turn = response.prepared.turn
        own_notices = turn.notices
        handed_off = asyncio.Event()
        response_task = self.deps.response_runner.inbox.track_inbox_response(
            self._run_pending_response(response, handed_off),
            name=f"inbox_response:{turn.event.event_id}",
            room_id=turn.room.room_id,
            # The claim moves to the response task, which releases it when it ends. If this dispatch is
            # cancelled while waiting for the lifecycle lock, it must not reopen the source meanwhile.
            claim=turn.claims[0],
            source_event_ids=response.handled_turn.source_event_ids,
        )
        # Synchronously transfer notice ownership to response_task (no intervening await):
        # 1. Fallback cleanup for any exit/cancellation before run_locked_response.
        # 2. Detach notices from PendingEvents and clear dispatcher cleanup so gate
        #    cancellation cannot release notices owned by the live response_task.
        if own_notices:
            response_task.add_done_callback(lambda _task, held=own_notices: _release_notices(held))
        owner.pop_all()
        turn.detach_notices()
        handoff_wait = asyncio.create_task(handed_off.wait())
        try:
            await asyncio.wait({handoff_wait, response_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            handoff_wait.cancel()
        # Surface failures before readiness to the gate; later failures belong
        # to the inbox even if they race FIRST_COMPLETED. Cancellation of the
        # inbox task is not cancellation of the gate drain.
        if response_task.done() and not response_task.cancelled() and not handed_off.is_set():
            response_task.result()

    async def _publish_voice_transcripts(self, prepared: _PreparedTextDispatch, handled_turn: TurnRecord) -> None:
        """Post the transcript of each voice message this turn answers, before its reply starts.

        A routed turn answers the person's messages its route names; this bot transcribed them itself.
        """
        target = prepared.dispatch.target
        routed_event_ids = prepared.turn.facts.routed_event_ids
        # A route's content is its steward's; no other message's content is read for transcripts.
        routed = prepared.turn.event.source["content"].get(ROUTE_VOICE_TRANSCRIPTS_KEY, {}) if routed_event_ids else {}
        for source_event_id in routed_event_ids or handled_turn.source_event_ids:
            voice = await self.deps.turn_store.prepared_voice_for_source(source_event_id)
            body = voice.body if voice is not None else routed.get(source_event_id)
            if body is None:
                continue
            transcript = PreparedIngress(
                sender=prepared.dispatch.requester_user_id,
                event_id=source_event_id,
                body=body,
                source={"content": voice.to_content() if voice is not None else {VOICE_TRANSCRIPT_KEY: True}},
            )
            reply = replace(target, reply_to_event_id=source_event_id)
            await self.deps.visible_voice_echo.publish(reply, transcript)

    async def _execute_route_plan(
        self,
        prepared: _PreparedTextDispatch,
        extra_content: dict[str, Any] | None,
    ) -> ResponseAction | None:
        """Route a turn as the room's steward, returning an action when the steward itself answers it."""
        turn = prepared.turn
        ids = prepared.handled_turn.source_event_ids
        route_event = turn.media_events[0] if turn.media_events and len(ids) == 1 else turn.event
        # Config application waits until the selection and its relay delivery finish.
        async with self.deps.runtime.admission_fence():
            with bot_judgment_observation(
                self.deps.ingress_hook_runner.hook_context,
                correlation_id=route_event.event_id,
                room_id=turn.room.room_id,
                thread_id=prepared.dispatch.target.resolved_thread_id,
            ):
                return await execute_router_relay(
                    self.deps,
                    turn.room,
                    route_event,
                    prepared.dispatch.context.thread_history,
                    prepared.dispatch.target.resolved_thread_id,
                    message=turn.event.body if turn.media_events else None,
                    requester_user_id=prepared.dispatch.requester_user_id,
                    restrictions=turn.facts.restrictions,
                    command_event_ids=prepared.dispatch.context.command_event_ids,
                    requires_model_history_refresh=prepared.dispatch.context.requires_model_history_refresh,
                    extra_content=extra_content,
                    media_events=list(turn.media_events) or None,
                    handled_turn=prepared.handled_turn,
                    prompt_is_structured=turn.current_prompt_is_structured,
                    mid_turn_mode=prepared.dispatch.mid_turn_mode,
                    has_unjoined_mentions=bool(prepared.dispatch.context.unjoined_mentioned_agents),
                )

    async def _has_newer_unresponded_in_thread(
        self,
        room: nio.MatrixRoom,
        event: PreparedIngress,
        run_identity: RunIdentity,
        thread_history: Sequence[ResolvedVisibleMessage],
        *,
        may_be_superseded_by_newer_requester_turn: bool,
    ) -> bool:
        """Return True when a newer unresponded message of the same run identity exists."""
        return await has_newer_unresponded_in_thread(
            event,
            run_identity,
            thread_history,
            may_be_superseded_by_newer_requester_turn=may_be_superseded_by_newer_requester_turn,
            pending_turns=self.deps.pending_turns,
            classify=partial(self.deps.ingress.classify_source, room_id=room.room_id),
            is_handled=partial(self.deps.turn_store.handled_among, room.room_id),
            for_another_participant=partial(self._for_another_participant, room),
            has_command_claim=partial(self.deps.turn_policy.has_command_claim, room.room_id),
            logger=self.deps.logger,
        )

    async def _for_another_participant(
        self,
        room: nio.MatrixRoom,
        event_id: str,
        source: Mapping[str, object],
        facts: IngressFacts,
    ) -> bool:
        """Return whether a message may be for other agents or people only, so this agent may never answer it.

        A voice message is judged by the transcript ingress stored for this agent;
        one not transcribed yet could be for anyone. An upload that mentions nobody
        takes whom it addresses from the caption coalescing batches it with, so by
        itself it could be for anyone too.
        """
        voice = await self.deps.turn_store.prepared_voice_for_source(event_id)
        content = voice.to_content() if voice is not None else source.get("content")
        mentions = mentions_another_participant(
            {**source, "content": content},
            self.deps.matrix_id,
            self.deps.runtime.config,
            self.deps.runtime_paths,
            room=room,
            requester_user_id=facts.run_requester_id,
            membership_index=self.deps.runtime.agent_reply_memberships,
            trust_skip_mentions=facts.sender_is_managed,
        )
        if mentions is None:
            return isinstance(content, dict) and is_matrix_media_msgtype(
                cast("dict[str, object]", content).get("msgtype"),
            )
        return mentions

    async def _agent_mention_may_wake(
        self,
        room: nio.MatrixRoom,
        envelope: MessageEnvelope,
        context: MessageContext,
    ) -> bool:
        """Return whether an agent-written message may wake this entity.

        The person it acts for must still be joined to the room, and agents stop waking each
        other once a conversation has the configured number of consecutive agent messages.
        """
        config = self.deps.runtime.config
        if envelope.origin.acting_sender_id is not None and not await is_requester_joined_to_room(
            self._client(),
            room,
            envelope.requester_id,
            config,
            self.deps.runtime_paths,
        ):
            self.deps.logger.info("agent_mention_ignored_requester_not_joined", requester_id=envelope.requester_id)
            return False
        limit = config.defaults.max_consecutive_agent_replies
        if await self.deps.resolver.consecutive_agent_messages(room.room_id, context.thread_id, limit=limit) >= limit:
            self.deps.logger.info("agent_mention_ignored_consecutive_agent_limit", limit=limit)
            return False
        return True

    async def _settle_unmentioned_managed_sender_before_hydration(
        self,
        turn: PreparedTurn,
        context_event: PreparedIngress,
    ) -> bool:
        """Settle managed chatter before thread hydration can make it retryable."""
        room, event, facts, handled_turn = turn.room, turn.event, turn.facts, turn.handled_turn
        requester_user_id = facts.run_requester_id
        origin = facts.origin
        if not origin.blocks_unmentioned_managed_sender:
            return False
        mentioned_agents, am_i_mentioned = self.deps.resolver.pre_hydration_mentions(
            room=room,
            event=event,
            payload_metadata=turn.payload,
        )
        if am_i_mentioned or not handled_turn.sources_all_from_requester(requester_user_id):
            return False
        target = self.deps.resolver.build_message_target(
            room_id=room.room_id,
            thread_id=turn.coalescing_key.thread_id,
            reply_to_event_id=event.event_id,
            event_source=context_event.source,
        )
        envelope = self.deps.resolver.build_envelope(
            event=event,
            facts=facts,
            target=target,
            mentioned_agents=mentioned_agents,
            attachment_ids=turn.payload.attachment_ids,
            active_follow_up=turn.active_follow_up,
        )
        if await self._message_received_hook_settles_turn(turn, envelope):
            return True
        self.deps.logger.debug(
            "ignore_unmentioned_agent_event",
            agent=origin.requester_entity_name,
            event_label="message",
            user_id=requester_user_id,
        )
        await self.deps.visible_responses.settle_source_events_ignored(handled_turn)
        return True

    def _desktop_disconnect_admission(self, turn: PreparedTurn) -> Callable[[], Awaitable[bool]] | None:
        if turn.command is None:
            return None
        return partial(self.deps.ingress.can_disconnect_own_desktop, turn.room, turn.facts, turn.command)

    async def _message_received_hook_settles_turn(
        self,
        turn: PreparedTurn,
        envelope: MessageEnvelope,
        *,
        or_desktop_disconnect: Callable[[], Awaitable[bool]] | None = None,
    ) -> bool:
        """Run the authorized ingress hook and settle when it blocks dispatch."""
        room, handled_turn = turn.room, turn.handled_turn
        hooks_start = time.monotonic()
        async with self.deps.ingress.admitted_reply_decision(
            envelope.requester_id,
            room.room_id,
            unanswered=handled_turn.source_event_ids,
            or_routed=True,
            or_desktop_disconnect=or_desktop_disconnect,
        ) as allowed:
            if not allowed:
                return True
            await self._check_queued_revisions(turn)
            # Routing and revoking a Desktop pairing grant neither chat access nor access to its hooks.
            suppressed = self.deps.turn_policy.can_reply_to_sender_in_room(
                envelope.requester_id,
                room.room_id,
            ) and await self.deps.ingress_hook_runner.emit_message_received_hooks(
                envelope=envelope,
                correlation_id=envelope.source_event_id,
                policy=hook_ingress_policy(envelope),
                routed=bool(turn.facts.routed_event_ids),
            )
        emit_elapsed_timing(
            "dispatch_handoff.prepare_dispatch.emit_message_received_hooks",
            hooks_start,
            suppressed=suppressed,
        )
        if not suppressed:
            return False
        # The hook's verdict only covers the revision it saw before yielding.
        await self._check_queued_revisions(turn)
        await self.deps.visible_responses.settle_source_events_ignored(handled_turn)
        return True

    async def _prepare_dispatch(self, turn: PreparedTurn) -> PreparedDispatch | None:
        """Build the shared dispatch context for one prepared inbound turn."""
        room, event, facts, handled_turn = turn.room, turn.event, turn.facts, turn.handled_turn
        requester_user_id = facts.run_requester_id
        thread_id = turn.coalescing_key.thread_id
        context_event = room_level_context_event(event) if thread_id is None else event
        if await self._settle_unmentioned_managed_sender_before_hydration(turn, context_event):
            return None
        target_start = time.monotonic()
        # The thread ingress decided, under the room's current thread mode. The
        # context reads the thread the target says the source is in, so the
        # two cannot disagree about which conversation this turn belongs to.
        target = self.deps.resolver.build_message_target(
            room_id=room.room_id,
            thread_id=thread_id,
            # A response to a finished reply answers the message that reply answered, and one to a hidden route
            # answers the person's message it names.
            reply_to_event_id=self.deps.ingress.entity_final_reply_original_event_id(event)
            or facts.routed_event_id
            or event.event_id,
            event_source=context_event.source,
        )
        if target.resolved_thread_id is not None:
            # Collection can move uploads across lanes; reserve for the fixed target before loading context.
            conversations = self.deps.response_runner.lifecycle_coordinator
            for claim in turn.claims:
                conversations.hold_interrupted_replay(claim, room.room_id, target.resolved_thread_id)
        emit_elapsed_timing(
            "dispatch_handoff.prepare_dispatch.build_message_target",
            target_start,
            resolved_thread_id=target.resolved_thread_id,
        )
        extract_context_start = time.monotonic()
        # A router relay of a human's message reads only the context the relay names.
        if turn.command is None and facts.router_relay and facts.original_sender_is_human:
            context = await self.deps.resolver.extract_trusted_router_relay_context(
                room,
                context_event,
                thread_id=target.source_thread_id,
                payload_metadata=turn.payload,
            )
            context_path = "trusted_router_relay"
        else:
            context = await self.deps.resolver.extract_dispatch_context(
                room,
                context_event,
                thread_id=target.source_thread_id,
                payload_metadata=turn.payload,
                requester_id=requester_user_id,
            )
            context_path = "normal" if turn.command is None else "command"
        emit_elapsed_timing(
            "dispatch_handoff.prepare_dispatch.extract_context",
            extract_context_start,
            path=context_path,
        )
        try:
            _apply_root_thread_model(self.deps, turn, target.resolved_thread_id, context.thread_history)
        except OSError:
            self.deps.logger.warning("Opening model storage failed", thread_id=target.resolved_thread_id, exc_info=True)
        _inherit_fork_thread_models(self.deps, turn, target.resolved_thread_id, context.thread_history)
        envelope_start = time.monotonic()
        envelope = self.deps.resolver.build_envelope(
            event=event,
            facts=facts,
            target=target,
            mentioned_agents=context.mentioned_agents,
            attachment_ids=turn.payload.attachment_ids,
            active_follow_up=turn.active_follow_up,
        )
        emit_elapsed_timing(
            "dispatch_handoff.prepare_dispatch.build_message_envelope",
            envelope_start,
            source_kind=envelope.source_kind,
        )
        if await self._message_received_hook_settles_turn(
            turn,
            envelope,
            or_desktop_disconnect=self._desktop_disconnect_admission(turn),
        ):
            return None

        origin = envelope.origin
        sender_agent_name = origin.requester_entity_name
        blocks_unmentioned_managed_sender = origin.blocks_unmentioned_managed_sender
        if (
            blocks_unmentioned_managed_sender
            and not context.am_i_mentioned
            and handled_turn.sources_all_from_requester(requester_user_id)
        ):
            self.deps.logger.debug(
                "ignore_unmentioned_agent_event",
                agent=sender_agent_name,
                event_label="message",
                user_id=requester_user_id,
            )
            await self.deps.visible_responses.settle_source_events_ignored(handled_turn)
            return None
        if blocks_unmentioned_managed_sender and not await self._agent_mention_may_wake(room, envelope, context):
            await self.deps.visible_responses.settle_source_events_ignored(handled_turn)
            return None

        return PreparedDispatch(
            requester_user_id=requester_user_id,
            context=context,
            target=target,
            correlation_id=event.event_id,
            envelope=envelope,
            current_prompt_is_structured=turn.current_prompt_is_structured,
            stopped_reply=turn.stopped_reply,
            mid_turn_mode=turn.mid_turn_mode,
            routed_team=bool(facts.routed_event_ids) and ROUTE_TEAM_OWNER_KEY in event.source,
            source_thread_id=EventInfo.from_event(event.source).thread_id,
            scheduled_history_budget=_scheduled_history_budget_for_dispatch(event, origin.intent),
            scheduled_model=_scheduled_model_for_dispatch(event, origin.intent),
            source_disposition=handled_turn.disposition_for(),
        )

    async def _commit_routed_edit(
        self,
        record: TurnRecord,
        event_id: str,
        *,
        prompt: str,
        revision: SourceEventRevision,
        disposition: SourceDisposition | None,
    ) -> dict[str, Any] | None:
        store = self.deps.turn_store
        await store.record_edit(
            record,
            edited_event_id=event_id,
            prompt=prompt,
            revision=revision,
            disposition=disposition,
        )
        current = await store.get_turn_record(record.source_event_ids[0])
        if (
            current is None
            or (current.source_event_revisions or {}).get(record.prompt_source_event_id(event_id)) != revision
        ):
            msg = "Routed edit changed before locked response preparation"
            raise RevisionSnapshotChangedError(msg)
        return store.build_run_metadata(current)

    async def _execute_response_action(
        self,
        room: nio.MatrixRoom,
        event: DispatchEvent,
        dispatch: PreparedDispatch,
        action: ResponseAction,
        payload_inputs: DispatchPayloadInputs,
        *,
        dispatch_started_at: float,
        handled_turn: TurnRecord,
        source_event_revisions: Mapping[str, SourceEventRevision] | None = None,
        queued_edit_ids: tuple[str, ...] = (),
        matrix_run_metadata: dict[str, Any] | None = None,
        on_lifecycle_reserved: Callable[[], None] | None = None,
        on_lifecycle_lock_acquired: Callable[[], None] | None = None,
        on_participation_approved: Callable[[], Awaitable[None]] | None = None,
        human_route: bool = False,
        mention_names: tuple[str, ...] = (),
        on_model_response_selected: Callable[[], Awaitable[None]] | None = None,
        notices: tuple[QueuedHumanNoticeReservation, ...] = (),
    ) -> None:
        """Execute one final response path for the resolved dispatch action."""
        dispatch_timing = get_dispatch_pipeline_timing(event.source)
        if dispatch_timing is not None:
            dispatch_timing.note(response_action_kind=action.kind)

        with bound_log_context(
            agent_id=self.deps.agent_name,
            requester_id=dispatch.requester_user_id,
            room_id=dispatch.target.room_id,
            thread_id=dispatch.target.resolved_thread_id,
            session_id=dispatch.target.session_id,
            reply_to_event_id=event.event_id,
            correlation_id=dispatch.correlation_id,
        ):
            if not dispatch.context.am_i_mentioned:
                self.deps.logger.info("Will respond to unmentioned turn")

            context_ready_monotonic = time.monotonic()

            if dispatch_timing is not None and isinstance(dispatch.context.thread_history, ThreadHistoryResult):
                dispatch_timing.note(**dispatch.context.thread_history.diagnostics)

            self.deps.logger.info("Processing", event_id=event.event_id)
            current_timestamp_ms = normalize_timestamp_ms(event.server_timestamp)
            turn_id = uuid4().hex
            team = action.form_team if action.kind == "team" else None
            route_ids = tuple(event.source.get(ROUTE_EVENT_TYPE, ()))
            prompt = event.body
            routed_revision = event.source.get("content", {}).get(ROUTE_REVISION_KEY)
            commit_routed_edit = None
            if len(route_ids) == 1 and handled_turn.turn_key is not None:
                source_id = handled_turn.prompt_source_event_id(route_ids[0])
                prompt = (handled_turn.source_event_prompts or {}).get(source_id, "")
                if selected := (handled_turn.source_event_revisions or {}).get(source_id):
                    routed_revision = list(selected)
                commit_routed_edit = partial(self._commit_routed_edit, handled_turn, route_ids[0])
            too_large = bool(route_ids and event.source["content"].get(ROUTE_TOO_LARGE_KEY))
            payload_preparation = (
                None
                if action.kind == "reject" and (not route_ids or too_large)
                else ResponsePayloadPreparation(
                    dispatch=dispatch,
                    room=room,
                    prompt=prompt,
                    action_kind=action.kind,
                    payload_inputs=payload_inputs,
                    target_member_names=team.eligible_member_names if team is not None else None,
                    dispatch_started_at=dispatch_started_at,
                    context_ready_monotonic=context_ready_monotonic,
                    routed_revision=routed_revision,
                    human_route=human_route,
                    commit_routed_edit=commit_routed_edit,
                    on_model_response_selected=on_model_response_selected,
                    select_team_mode=team is not None and team.intent is not TeamIntent.CONFIGURED_TEAM,
                )
            )

            response_request = ResponseRequest(
                thread_history=dispatch.context.thread_history,
                member_display_names=room_member_display_names(room),
                prompt=prompt,
                mention_names=mention_names,
                disposition=None if too_large else handled_turn.disposition_for(),
                sources=ResponseSources(
                    pending_event_ids=tuple(
                        dict.fromkeys((event.event_id, *handled_turn.source_event_ids)),
                    ),
                    logical_source_event_ids=handled_turn.source_event_ids,
                    discovery_event_ids=handled_turn.discovery_event_ids,
                ),
                prompt_source_event_ids=route_ids,
                user_id=dispatch.requester_user_id,
                # A replay finds the reply its earlier attempt left through the reply's records.
                response_envelope=dispatch.envelope,
                correlation_id=dispatch.correlation_id,
                turn_id=turn_id,
                matrix_run_metadata=matrix_run_metadata,
                requires_model_history_refresh=dispatch.context.requires_model_history_refresh,
                scheduled_history_budget=dispatch.scheduled_history_budget,
                scheduled_model=dispatch.scheduled_model,
                silent_schedule=_silent_run_source(event, dispatch, handled_turn.source_event_ids, route_ids),
                participation=action.participation,
                on_participation_approved=on_participation_approved,
                payload_preparation=payload_preparation,
                current_timestamp_ms=current_timestamp_ms,
                current_prompt_is_structured=dispatch.current_prompt_is_structured,
                mid_turn_mode=dispatch.mid_turn_mode,
                pipeline_timing=dispatch_timing,
                on_lifecycle_reserved=on_lifecycle_reserved,
                on_lifecycle_lock_acquired=on_lifecycle_lock_acquired,
                notices=notices,
                source_event_revisions=source_event_revisions,
                prepare_source_turn=lambda history: self.deps.turn_store.prepare_pending_response_source(
                    target=dispatch.target,
                    source_event_ids=handled_turn.source_event_ids,
                    thread_history=history,
                    selected_revision_ids=queued_edit_ids,
                ),
            )
            fate = await run_response_action(self.deps.response_runner, response_request, action)
            # A reply's records settle the sources it took and record the turn answered; the rest settle here.
            await self.deps.visible_responses.settle_turn_fate(fate, handled_turn, room_id=dispatch.target.room_id)
