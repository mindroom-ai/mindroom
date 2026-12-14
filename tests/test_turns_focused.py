"""Focused unit tests for the turn owners built from their constructor-injected collaborators.

These tests construct ``TurnIngress``, ``TurnDispatcher``, ``InteractiveSelections``, and
``VoiceIngress`` directly from their deps — no ``AgentBot``/orchestrator boot — with real ``TurnPolicy``, ``ConversationResolver``,
``TurnStore`` (journal-backed turn rows), and ``CoalescingGate`` collaborators, and typed
recording fakes only at the execution and delivery seams (``ResponseRunner``,
``DeliveryGateway``). They pin the turn contract: precheck filtering (via ``IngressValidator``),
replay-guard rejection, policy decision routing, ingress-level command dispatch
with terminal TurnStore outcomes (commands are control inputs that never enter
the coalescing gate), durable dedup across restarts, and the interactive
selection path.
"""

from __future__ import annotations

import asyncio
import inspect
import json
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, fields, replace
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import nio
import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from mindroom import constants, interactive, run_metadata_keys
from mindroom import matrix_content_keys as content_keys
from mindroom.ai_policy import AIPolicyError
from mindroom.ai_runtime import queued_message_signal_context, queued_notice_after_tool_batch
from mindroom.authorization import ReplyMembershipPendingError
from mindroom.background_tasks import run_coroutine_until_complete, wait_for_background_tasks
from mindroom.bot_runtime_view import BotRuntimeState, RunPhase
from mindroom.coalescing.batch import (
    CoalescingKey,
    PendingEvent,
    PreparedTurn,
    RequesterCoalescingOwner,
    active_follow_up_coalescing_key,
    build_prepared_turn,
    pending_event_addressing,
    requester_coalescing_key,
)
from mindroom.coalescing.cleanup import ReadyPendingEvent
from mindroom.coalescing.gate import CoalescingGate
from mindroom.coalescing.ingress_lanes import _IngressAdmissionClosedError
from mindroom.command_turn_executor import CommandTurnExecutor, CommandTurnExecutorDeps
from mindroom.commands.parsing import CommandType, command_parser
from mindroom.config.access import ResponderAccessConfig
from mindroom.config.agent import AgentConfig
from mindroom.config.judgment import LLMJudgmentConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig, ModelConfig, RouterConfig
from mindroom.config.participation import ParticipationConfig
from mindroom.config.personal_agents import PersonalAgentRoster, PersonalAgentRosterEntry, personal_agent_roster_path
from mindroom.config.plugin import PluginEntryConfig
from mindroom.config.voice import VoiceSTTConfig
from mindroom.constants import ROUTER_AGENT_NAME, WAKE_MENTIONED_KEY
from mindroom.contacts.store import ContactParty, ContactRecord, ContactSide, update_contacts
from mindroom.conversation_resolver import ConversationResolver, ConversationResolverDeps, MessageContext
from mindroom.conversation_state_writer import ConversationStateWriter, ConversationStateWriterDeps
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.desktop import DESKTOP_PAIRING_GUIDANCE
from mindroom.desktop.credentials import load_desktop_credentials
from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_recovery_context import turn_dispatch_recovery_scope
from mindroom.dispatch_source import (
    EDIT_SOURCE_KIND,
    EXTERNAL_TRIGGER_SOURCE_KIND,
    HOOK_DISPATCH_SOURCE_KIND,
    INTERACTIVE_SELECTION_SOURCE_KIND,
    MEDIA_SOURCE_KIND,
    MESSAGE_SOURCE_KIND,
    REACTIVE_TRIGGER_SOURCE_KIND,
    SCHEDULED_SOURCE_KIND,
    SILENT_SCHEDULE_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    VOICE_SOURCE_KIND,
    ScheduledHistoryBudget,
)
from mindroom.entity_resolution import entity_identity_registry
from mindroom.event_journal import journal, turn_rows
from mindroom.event_journal.identity import journal_principal_id
from mindroom.event_journal.models import (
    ConversationPage,
    EventClass,
    EventKind,
    InboundEvent,
    RefreshRequest,
    SemanticConsumer,
    VisibleMessage,
)
from mindroom.event_journal.opening import open_event_journal
from mindroom.event_journal.store import EventJournalStore, PrincipalStore
from mindroom.event_journal.turn_rows import TurnRecordStore
from mindroom.execution_preparation import _build_unseen_context_messages, render_prepared_messages_text
from mindroom.hooks.context import HookContextSupport, MessageReceivedContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.ingress import IngressHookRunner
from mindroom.hooks.registry import HookRegistry, HookRegistryState
from mindroom.hooks.types import EVENT_MESSAGE_RECEIVED
from mindroom.inbound_turn_normalizer import (
    InboundTurnNormalizer,
    InboundTurnNormalizerDeps,
    TextNormalizationRequest,
    VoiceNormalizationRequest,
    _VoiceNormalizationResult,
)
from mindroom.ingress_validation import IngressValidator, IngressValidatorDeps
from mindroom.interactive_models import InteractivePrompt, InteractiveSelection, interactive_prompt_content
from mindroom.journal_dispatch import JournalCallbacks, JournalDispatcher, _route_as_message
from mindroom.llm.media import Audio
from mindroom.llm.messages import Message
from mindroom.logging_config import get_logger
from mindroom.matrix.client_delivery import build_edit_event_content
from mindroom.matrix.client_visible_messages import RawRoomEventResponse
from mindroom.matrix.conversation_reads import ConversationReader  # noqa: TC001
from mindroom.matrix.journal_ingress import _inbound_event, _projected_event
from mindroom.matrix.large_messages import prepare_large_message
from mindroom.matrix.media import carried_media_content
from mindroom.matrix.provenance import OutboundProvenance, stamped
from mindroom.matrix.room_history_reads import UnresolvedOpaqueRoomHistoryError
from mindroom.matrix.segmented_messages import segment_matrix_content
from mindroom.matrix.thread_history_result import thread_history_result
from mindroom.matrix.thread_membership import ThreadMembershipLookupError
from mindroom.matrix_content_keys import DURABLE_DELIVERY_ID_KEY
from mindroom.message_target import MessageTarget
from mindroom.mid_turn import MidTurnGate, MidTurnMode
from mindroom.reply_lifecycle import WriteStage as DeliveryStage
from mindroom.reply_scope import ReplyRuntime
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_admission import ResponseAdmissionRefusedError
from mindroom.response_lifecycle import QueuedHumanNoticeReservation, ResponseLifecycleCoordinator, _Conversation
from mindroom.response_payload_preparation import (
    _STEER_CONTINUATION_LINE,
    DispatchPayloadInputs,
    ResponsePayloadPreparation,
    ResponsePayloadPreparer,
)
from mindroom.response_sources import EligiblePrompt, Owned, ResponseSources, SourceFate, Unclaimed, UnclaimedReason
from mindroom.router.relay import execute_router_relay
from mindroom.routing_judgment import ResponderSelection
from mindroom.runtime_shutdown import ORDERLY_SHUTDOWN
from mindroom.scheduling.executor import _prepare_scheduled_trigger
from mindroom.scheduling.tasks import ScheduledWorkflow
from mindroom.steward_duties import runs_room_hooks
from mindroom.thread_models import resolve_thread_model_override
from mindroom.thread_utils import analyze_message_mentions
from mindroom.tool_system.runtime_context import ToolRuntimeSupport
from mindroom.turn_origin import TurnIntent
from mindroom.turn_policy import PreparedDispatch, ResponseAction, TurnPolicy
from mindroom.turn_record import PreparedVoiceSource, SourceDisposition, TurnRecord
from mindroom.turn_restrictions import TurnRestrictions
from mindroom.turn_store import (
    ClaimContended,
    ClaimRefused,
    TurnClaim,
    TurnStore,
    TurnStoreDeps,
)
from mindroom.turns.dispatch import TurnDispatchDeps, TurnDispatcher
from mindroom.turns.facts import command_for
from mindroom.turns.ingress import TurnIngress, TurnIngressDeps
from mindroom.turns.interactive_selection import (
    InteractiveSelectionDispatch,
    InteractiveSelections,
    InteractiveSelectionsDeps,
)
from mindroom.turns.queued_notice import mark_waiting_for_approval
from mindroom.visible_response_reconciliation import VisibleResponseReconciler, VisibleResponseReconcilerDeps
from mindroom.voice import handler as voice_handler
from mindroom.voice.ingress import VoiceIngress, VoiceIngressDeps
from mindroom.voice.readiness import VoiceReadiness
from mindroom.voice.visible_voice_echo import VisibleVoiceEchoLifecycle
from tests.access_schema_support import (
    joined_members_response,
    member_event,
    refresh_memberships,
    with_responder_access,
)
from tests.ai_policy_helpers import forbid_outbound_network as forbid_outbound_network  # noqa: PLC0414 - pytest fixture
from tests.authorization_helpers import (
    make_test_turn_policy_deps,
)
from tests.desktop_roster_helpers import seed_desktop_document
from tests.fakes.scripted_model import ScriptedModel, answer
from tests.identity_helpers import persist_entity_accounts
from tests.journal_helpers import admit_dispatch_event, answer_journal_source
from tests.reply_span_helpers import no_reply_jobs
from tests.reply_turn_helpers import runner_for
from tests.response_runner_helpers import _bot
from tests.runtime_fakes import ReadyRuntime, ready_runtime
from tests.runtime_fixture_helpers import (
    bind_runtime_paths,
    make_conversation_reader_mock,
    make_matrix_client_mock,
    make_relation_lookup,
    runtime_paths_for,
    test_runtime_paths,
)
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.delivery import parsed_route
from tests.support.turn_deps import unwrap_extracted_collaborator
from tests.support.turn_inputs import make_ingress_facts, make_pending_event, request_envelope
from tests.support.turn_mocks import install_model_providers, make_visible_message
from tests.turn_dispatch_helpers import make_test_turn, mentioned_voice_event, nothing_else_queued

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Coroutine, Iterable, Mapping
    from pathlib import Path

    from mindroom.coalescing.gate import CoalescingDrainResult
    from mindroom.coalescing.ingress_ticket import IngressTicket
    from mindroom.delivery_gateway import DeliveryGateway, EditTextRequest, SendTextRequest
    from mindroom.hooks.context import MessageEnvelope
    from mindroom.judgment.state import JudgmentRequest
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.matrix.event_info import EventInfo
    from mindroom.matrix.identity import MatrixID
    from mindroom.matrix.thread_history_result import ThreadHistoryResult
    from mindroom.response_runner import ResponseRunner
    from mindroom.teams.formation import TeamResolution
    from mindroom.turn_record import FixedReply
    from mindroom.turns.facts import IngressFacts

_ROOM_ID = "!focused:localhost"
_SENDER = "@user:localhost"
_SELECTION_FACTS = make_ingress_facts(_SENDER, source_kind=INTERACTIVE_SELECTION_SOURCE_KIND)
_EVENT_ID = "$event:localhost"
_THREAD_ROOT = "$root:localhost"


@dataclass
class _ImmediateLifecycleReservation:
    """A response lifecycle an idle conversation grants at once."""

    async def wait_until_acquired(self, *, on_lock_wait: object = None) -> None:  # noqa: ARG002
        return None

    async def release(self) -> None:
        return None


@dataclass
class _RecordingConversations:
    """Stand-in for the runner's conversation coordinator, none of whose conversations has a running reply.

    It is its own object, as the real coordinator is, so asking the runner itself for any of this fails.
    """

    # Whether a pending approval holds every conversation.
    held_for_approval: bool = False
    # The queued messages whose edits ingress applied, which a restart's continued reply no longer covers.
    edited_sources: list[str] = field(default_factory=list)
    # The messages ingress asked to have told to a running reply.
    notice_requests: list[str] = field(default_factory=list)

    def has_active_response_for_target(self, target: MessageTarget) -> bool:  # noqa: ARG002
        return False

    def approval_holds(self, room_id: str, thread_id: str | None) -> tuple[str, ...]:  # noqa: ARG002
        return ("approval",) if self.held_for_approval else ()

    def note_edited_source(self, source_event_id: str) -> None:
        self.edited_sources.append(source_event_id)

    async def reserve_response_lifecycle(self, response_envelope: MessageEnvelope) -> _ImmediateLifecycleReservation:  # noqa: ARG002
        return _ImmediateLifecycleReservation()

    def reserve_waiting_human_message(
        self,
        *,
        target: MessageTarget,
        response_envelope: MessageEnvelope,
        mentions_nobody: bool = False,  # noqa: ARG002
        transcript: str | None = None,  # noqa: ARG002
        mode: MidTurnMode = MidTurnMode.AUTO,  # noqa: ARG002
        visible_event_ids: tuple[str, ...] | None = None,  # noqa: ARG002
    ) -> QueuedHumanNoticeReservation | None:
        """Reserve nothing, as a conversation with no running reply does, for a call the coordinator would accept."""
        assert target.lifecycle_key == response_envelope.target.lifecycle_key
        self.notice_requests.append(response_envelope.source_event_id)
        return None


@dataclass
class _RecordingResponseRunner:
    """Typed ResponseRunner stand-in that records the execution-seam requests.

    Mirrors the two runner seams the turn owners depend on: the request entry
    points (``generate_response`` / ``generate_team_response_helper``) and the
    runner-owned inbox-task ownership (``track_inbox_response``), where the
    dispatch handoff completes once the request signals
    readiness and the response keeps running on a
    runner-owned task.
    """

    # Whether the reply answers its sources; one that does not leaves them owned but unanswered, as a reply an
    # approval holds does.
    answers: bool = True
    pre_lock_error: Exception | None = None
    deferred_sync_restart_error: asyncio.CancelledError | None = None
    # Participation declined the turn before any reply existed, leaving its caller to record and settle it.
    complete_without_response: bool = False
    requests: list[ResponseRequest] = field(default_factory=list)
    model_responses_started: int = 0
    fixed_replies: list[tuple[ResponseRequest, FixedReply]] = field(default_factory=list)
    response_started: asyncio.Event = field(default_factory=asyncio.Event)
    inbox_tasks: list[asyncio.Task[None]] = field(default_factory=list)
    recovery_proof_checks: list[Callable[[], bool | Awaitable[bool]]] = field(default_factory=list)
    # The room and exact sources each runner-owned task returns to the journal when it finishes.
    inbox_sources: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)
    claims: list[TurnClaim] = field(default_factory=list)
    # Whose run phase decides, as the runner's inbox does, whether orderly process shutdown closed task ownership.
    runtime: BotRuntimeState = field(kw_only=True)
    # Records a turn answered, as a reply's records do when its answer settles its sources.
    answered: Callable[[tuple[str, ...]], Awaitable[None]] | None = None
    # The conversations the runner shares, which ingress and dispatch ask about a running reply or a pending approval.
    lifecycle_coordinator: _RecordingConversations = field(default_factory=_RecordingConversations)

    @property
    def inbox(self) -> _RecordingResponseRunner:
        """Stand in for the runner's inbox ownership too, which ``track_inbox_response`` records."""
        return self

    def track_inbox_response(
        self,
        response: Coroutine[Any, Any, None],
        *,
        name: str,
        room_id: str,
        recovery_proof_ready: Callable[[], bool | Awaitable[bool]],
        claim: TurnClaim | None = None,
        source_event_ids: tuple[str, ...] = (),
    ) -> asyncio.Task[None]:
        if self.runtime.phase is RunPhase.SHUTTING_DOWN:
            response.close()
            if claim is not None:
                claim.release()
            raise ResponseAdmissionRefusedError
        self.recovery_proof_checks.append(recovery_proof_ready)
        self.inbox_sources.append((room_id, source_event_ids))
        task = asyncio.get_running_loop().create_task(response, name=name)
        if claim is not None:
            # Like the runner, release the handed-off claim when the task ends, however early.
            self.claims.append(claim)
            task.add_done_callback(lambda _finished: claim.release())
        self.inbox_tasks.append(task)
        return task

    async def settle_inbox_responses(self) -> None:
        """Await every runner-owned response task, surfacing its failures."""
        for task in self.inbox_tasks:
            await task

    def placeholder_ai_run_content(self, target: MessageTarget, *, requester_id: str | None) -> dict[str, Any]:  # noqa: ARG002
        """Name no model on a selection's acknowledgement; these tests follow its sources, not its content."""
        return {}

    async def generate_response(self, request: ResponseRequest) -> SourceFate:
        self.requests.append(request)
        self.response_started.set()
        if self.pre_lock_error is not None:
            raise self.pre_lock_error
        _signal_handoff(request)
        if (fate := await _suppressed_before_reply(request)) is not None:
            return fate
        preparation = request.payload_preparation
        if preparation is not None and preparation.on_model_response_selected is not None:
            await preparation.on_model_response_selected()
        if self.complete_without_response:
            return Unclaimed(UnclaimedReason.DECLINED)
        self.model_responses_started += 1
        if self.answers and self.answered is not None:
            await self.answered(request.sources.logical_source_event_ids)
        if self.deferred_sync_restart_error is not None:
            raise self.deferred_sync_restart_error
        # The reply's records own the sources, whether or not they answered them.
        return Owned()

    async def deliver_fixed_reply(self, request: ResponseRequest, reply: FixedReply) -> SourceFate:
        self.fixed_replies.append((request, reply))
        _signal_handoff(request)
        return Owned()

    async def generate_team_response_helper(
        self,
        request: ResponseRequest,
        *,
        member_names: object,  # noqa: ARG002
        team_mode: str,  # noqa: ARG002
    ) -> SourceFate:
        if self.pre_lock_error is not None:
            raise self.pre_lock_error
        _signal_handoff(request)
        if (fate := await _suppressed_before_reply(request)) is not None:
            return fate
        preparation = request.payload_preparation
        if preparation is not None and preparation.on_model_response_selected is not None:
            await preparation.on_model_response_selected()
        self.model_responses_started += 1
        if self.answers and self.answered is not None:
            await self.answered(request.sources.logical_source_event_ids)
        return Owned()


def _signal_handoff(request: ResponseRequest) -> None:
    if (handoff := request.on_lifecycle_reserved or request.on_lifecycle_lock_acquired) is not None:
        handoff()


async def _suppressed_before_reply(request: ResponseRequest) -> SourceFate | None:
    """Apply the locked source gate as the runner does before any reply exists; return the fate that ended it, if any."""
    if request.prepare_source_turn is None:
        return None
    preparation = await request.prepare_source_turn(request.thread_history)
    if not preparation.invalid:
        return None
    return Unclaimed(UnclaimedReason.TERMINAL_SOURCES, preparation)


@dataclass
class _RecordingDeliveryGateway:
    """Typed DeliveryGateway stand-in that records visible sends."""

    sent: list[SendTextRequest] = field(default_factory=list)
    # The content of each hidden route event a steward sent.
    routes: list[dict[str, Any]] = field(default_factory=list)
    edited: list[EditTextRequest] = field(default_factory=list)
    # Whether a reply owns the event a dispatch failure names, as one owns every acknowledgement.
    replies_own_events: bool = False
    failed_dispatches: list[tuple[str, str]] = field(default_factory=list)
    # Records a turn answered, as a reply's records do when its failure notice settles its sources.
    answered: Callable[[tuple[str, ...]], Awaitable[None]] | None = None
    reactions: list[tuple[str, str, str]] = field(default_factory=list)
    # What the reply's records answer a superseded replay: ``None`` when no reply has its sources.
    supersede_result: bool | None = None

    async def send_judgment_reaction(self, *, turn_id: str, room_id: str, event_id: str, key: str, kind: str) -> None:  # noqa: ARG002
        self.reactions.append((event_id, key, kind))

    async def supersede_replay(self, _source_event_ids: tuple[str, ...]) -> bool | None:
        """Return what the fixture says the reply's records answer."""
        return self.supersede_result

    async def send_text(self, request: SendTextRequest) -> str | None:
        self.sent.append(request)
        return f"$sent-{len(self.sent)}:localhost"

    async def send_route(self, _room_id: str, content: dict[str, Any], *, provenance: OutboundProvenance) -> str | None:
        self.routes.append(stamped(content, provenance, event_type=content_keys.ROUTE_EVENT_TYPE))
        return f"$route-{len(self.routes)}:localhost"

    async def sent_route(self, _room_id: str, _source_event_ids: object) -> str | None:
        return None

    async def edit_text(self, request: EditTextRequest) -> bool:
        self.edited.append(request)
        return True

    async def settle_unclaimed_reply(self, _source_event_ids: tuple[str, ...], *, source_deleted: bool) -> bool:  # noqa: ARG002
        """Report that no reply holds the sources, as no reply records exist here."""
        return False

    async def fail_reply_dispatch(
        self,
        event_id: str,
        error_text: str,
        *,
        error_info: Mapping[str, Any] | None = None,
    ) -> bool:
        del error_info
        """Record the failure a reply shows, when the fixture says a reply owns the event."""
        if not self.replies_own_events:
            return False
        self.failed_dispatches.append((event_id, error_text))
        sent = next(request for index, request in enumerate(self.sent, 1) if event_id == f"$sent-{index}:localhost")
        if self.answered is not None and sent.reply_write is not None:
            await self.answered(sent.reply_write.span.sources.logical_source_event_ids)
        return True


@dataclass
class _SpyTurnPolicy:
    """Delegating TurnPolicy wrapper that counts policy evaluations."""

    inner: TurnPolicy
    plan_turn_calls: int = 0

    def can_reply_to_sender_in_room(
        self,
        sender_id: str,
        room_id: str,
        *,
        observed_room: nio.MatrixRoom | None = None,
    ) -> bool:
        return self.inner.can_reply_to_sender_in_room(sender_id, room_id, observed_room=observed_room)

    async def responder_candidates_for_room(
        self,
        room: nio.MatrixRoom,
        requester_user_id: str,
    ) -> list[MatrixID]:
        return await self.inner.responder_candidates_for_room(room, requester_user_id)

    def resolve_routed_team(self, members: list[MatrixID], responder_pool: list[MatrixID]) -> TeamResolution:
        return self.inner.resolve_routed_team(members, responder_pool)

    def response_owner_for_team_resolution(
        self,
        resolution: TeamResolution,
        responder_pool: list[MatrixID],
    ) -> MatrixID | None:
        return self.inner.response_owner_for_team_resolution(resolution, responder_pool)

    def adaptive_participation(self, **kwargs: Any) -> Any:  # noqa: ANN401
        return self.inner.adaptive_participation(**kwargs)

    def may_use_adaptive_participation_before_history(
        self,
        *,
        context: MessageContext,
        room: nio.MatrixRoom,
        requester_user_id: str,
    ) -> ParticipationConfig | None:
        return self.inner.may_use_adaptive_participation_before_history(
            context=context,
            room=room,
            requester_user_id=requester_user_id,
        )

    def routes_for_sender_in_room(
        self,
        sender_id: str,
        room_id: str,
        *,
        observed_room: nio.MatrixRoom | None = None,
    ) -> bool:
        return self.inner.routes_for_sender_in_room(sender_id, room_id, observed_room=observed_room)

    def is_room_steward(self, room_id: str) -> bool:
        return self.inner.is_room_steward(room_id)

    async def has_command_claim(self, room_id: str, event_id: str) -> bool:
        return await self.inner.has_command_claim(room_id, event_id)

    async def aims_command_at_me(self, *args: Any, **kwargs: Any) -> bool:  # noqa: ANN401
        return await self.inner.aims_command_at_me(*args, **kwargs)

    def not_for_this_agent(self, *args: Any) -> bool:  # noqa: ANN401
        return self.inner.not_for_this_agent(*args)

    def effective_response_action(self, action: ResponseAction) -> ResponseAction:
        return self.inner.effective_response_action(action)

    async def plan_turn(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        self.plan_turn_calls += 1
        return await self.inner.plan_turn(*args, **kwargs)


async def _claim_semantic_consumer(_consumer: SemanticConsumer) -> bool:
    """Record nothing: these turns run outside a journal callback, as a fresh event's would before its claim."""
    return True


async def _no_personal_room_command(*_args: object) -> bool:
    """No personal-room onboarding is configured in these tests."""
    return False


class _UnusedEditRegenerator:
    """Edit-regeneration stub: the edit path must not run in these tests."""

    async def handle_message_edit(
        self,
        room: nio.MatrixRoom,  # noqa: ARG002
        event: nio.RoomMessageText,  # noqa: ARG002
        event_info: EventInfo,  # noqa: ARG002
        facts: IngressFacts,  # noqa: ARG002
    ) -> None:
        msg = "Edit regeneration must not run in focused turn tests"
        raise AssertionError(msg)


@dataclass
class _Harness:
    """One set of directly constructed turn owners plus their observable seams."""

    runtime: BotRuntimeState
    ingress: TurnIngress
    dispatcher: TurnDispatcher
    selections: InteractiveSelections
    voice: VoiceIngress
    policy: _SpyTurnPolicy
    runner: _RecordingResponseRunner
    gateway: _RecordingDeliveryGateway
    journal_store: EventJournalStore
    journal_principal: PrincipalStore
    turn_store: TurnStore
    gate: CoalescingGate
    gate_batches: list[PreparedTurn]
    ignored_dispatch_sources: list[tuple[str, ...]]
    retried_dispatch_sources: list[tuple[str, ...]]

    async def deliver(self, room: nio.MatrixRoom, event: nio.RoomMessageText) -> None:
        """Run one inbound text turn end-to-end, settling runner-owned responses.

        Conversational responses keep running on runner-owned inbox tasks after
        the gate handoff completes, so assertions must wait for those tasks too.
        """
        await self.ingress.handle_text_event(room, event)
        await self.gate.drain_all()
        await self.runner.settle_inbox_responses()


def _conversation_page(messages: Iterable[ResolvedVisibleMessage]) -> ConversationPage:
    """Return the projected page a reader would serve for these messages."""
    return ConversationPage(
        messages=tuple(
            VisibleMessage(
                logical_event_id=message.event_id,
                room_id=_ROOM_ID,
                thread_id=_THREAD_ROOT,
                sender=message.sender,
                created_ts=message.timestamp or 0,
                revision_event_id=message.event_id,
                revision_ts=message.timestamp or 0,
                content=dict(message.content),
            )
            for message in messages
        ),
        refresh_pending=(),
        next_cursor=None,
    )


def _serve_conversation(harness: _Harness, messages: Iterable[ResolvedVisibleMessage]) -> None:
    """Point one harness's reader at these messages after it was constructed."""
    page = _conversation_page(messages)
    reader = harness.ingress.deps.resolver.deps.conversation_reader
    reader.read.return_value = page
    reader.read_strict.return_value = page


def _conversation_reader(thread_history: ThreadHistoryResult | None = None) -> ConversationReader:
    """Return a reader for a harness that has no journal store behind it.

    Not the same thing as stubbing a reader that does: these harnesses build a
    resolver directly, so there is no projection to reach and a fake page is
    the honest analogue of the conversation-cache mock they already carry.
    """
    page = _conversation_page(thread_history or ())
    return cast(
        "ConversationReader",
        SimpleNamespace(
            may_have_unread_history=AsyncMock(return_value=False),
            hydration_was_truncated=AsyncMock(return_value=False),
            read=AsyncMock(return_value=page),
            read_strict=AsyncMock(return_value=page),
        ),
    )


_VOICE_READINESS_FIELDS = frozenset({"normalizer", "turn_store", "logger"})


async def _cleanup_failed_task(task: asyncio.Task[object]) -> None:
    """Cancel a child without replacing the original failure or waiting indefinitely."""

    def retrieve_result(finished: asyncio.Task[object]) -> None:
        with suppress(BaseException):
            finished.result()

    # Keep retrieving exceptions even if the task outlasts the cancellation deadline.
    task.add_done_callback(retrieve_result)
    if not task.done():
        task.cancel()
    with suppress(BaseException):
        await asyncio.wait({task}, timeout=SETTLE_TIMEOUT_SECONDS)


def _observe_admission_wait(harness: _Harness, monkeypatch: pytest.MonkeyPatch) -> asyncio.Event:
    """Return an event set once a decision waits for the runtime to reopen response admission."""
    wait_for_admission_or_shutdown = harness.runtime.wait_for_admission_or_shutdown
    started = asyncio.Event()

    async def observed_wait() -> bool:
        started.set()
        return await wait_for_admission_or_shutdown()

    monkeypatch.setattr(harness.runtime, "wait_for_admission_or_shutdown", observed_wait)
    return started


def _replace_harness_deps(harness: _Harness, **changes: object) -> None:
    """Swap collaborators in place on every turn owner whose deps name them, voice readiness included.

    In place, because the gate keeps the owners it was built with.
    """
    owners = (harness.ingress, harness.dispatcher, harness.selections, harness.voice)
    known = _VOICE_READINESS_FIELDS.union(*(owner.deps.__dataclass_fields__ for owner in owners))
    unknown = set(changes) - known
    assert not unknown, f"not a turn owner collaborator: {sorted(unknown)}"
    for owner in owners:
        owner_changes = {name: value for name, value in changes.items() if name in owner.deps.__dataclass_fields__}
        if owner_changes:
            owner.deps = replace(owner.deps, **owner_changes)
    readiness_changes = {name: value for name, value in changes.items() if name in _VOICE_READINESS_FIELDS}
    if readiness_changes:
        harness.voice.deps = replace(
            harness.voice.deps,
            readiness=replace(harness.voice.deps.readiness, **readiness_changes),
        )


def _build_harness(
    config: Config,
    storage_path: Path,
    *,
    agent_name: str = "general",
    thread_history: ThreadHistoryResult | None = None,
    debounce_seconds: float = 0.0,
) -> _Harness:
    """Construct the turn owners from typed collaborators without booting a bot."""
    runtime_paths = runtime_paths_for(config)
    registry = entity_identity_registry(config, runtime_paths)
    matrix_id = registry.current_id(agent_name)
    logger = get_logger("test_turns_focused")
    runtime = BotRuntimeState(
        orchestrator=ready_runtime(config, runtime_paths),
        client=make_matrix_client_mock(user_id=matrix_id.full_id),
    )

    conversation_reader = _conversation_reader(thread_history)
    resolver = ConversationResolver(
        ConversationResolverDeps(
            runtime=runtime,
            logger=logger,
            runtime_paths=runtime_paths,
            agent_name=agent_name,
            matrix_id=matrix_id,
            relations=make_relation_lookup(),
            conversation_reader=conversation_reader,
            claimed_command_events=lambda room_id, event_ids: (
                runtime.orchestrator.event_journal_store().command_events_among(room_id, event_ids)
            ),
        ),
    )
    normalizer = InboundTurnNormalizer(
        InboundTurnNormalizerDeps(
            runtime=runtime,
            logger=logger,
            storage_path=storage_path,
            runtime_paths=runtime_paths,
        ),
    )
    state_writer = ConversationStateWriter(
        ConversationStateWriterDeps(
            runtime=runtime,
            logger=logger,
            runtime_paths=runtime_paths,
            agent_name=agent_name,
        ),
    )
    hook_context = HookContextSupport(
        runtime=runtime,
        runtime_paths=runtime_paths,
        agent_name=agent_name,
        hook_registry_state=HookRegistryState(HookRegistry.empty()),
        conversation_reader=conversation_reader,
        logger=get_logger("tests.hooks"),
    )
    tool_runtime = ToolRuntimeSupport(
        runtime=runtime,
        runtime_paths=runtime_paths,
        storage_path=storage_path,
        agent_name=agent_name,
        matrix_id=matrix_id,
        resolver=resolver,
        hook_context=hook_context,
        membership=MagicMock(),
    )
    journal_store = open_event_journal(
        config.event_journal,
        runtime_paths=runtime_paths,
        storage_path=storage_path,
    ).store
    journal_principal = journal_store.principal(journal_principal_id(agent_name, matrix_id.full_id))
    turn_store = TurnStore(
        TurnStoreDeps(
            turn_records=journal_store.turn_records(agent_name),
            legacy_responses_file=None,
            state_writer=state_writer,
            tool_runtime=tool_runtime,
            response_recovery_state=journal_principal.response_recovery_state,
            # Resolved late: the retry recorder is defined below, with the turn owners'.
            retry_dispatch_sources=lambda room_id, event_ids: _retry_dispatch_sources(room_id, event_ids),
        ),
    )
    policy = _SpyTurnPolicy(
        TurnPolicy(
            make_test_turn_policy_deps(
                runtime=runtime,
                logger=logger,
                runtime_paths=runtime_paths,
                agent_name=agent_name,
                matrix_id=matrix_id,
                agent_reply_memberships=runtime.agent_reply_memberships,
            ),
        ),
    )

    async def _answered(logical_source_event_ids: tuple[str, ...]) -> None:
        # The reply's records complete the turn when they settle its sources.
        assert await turn_store.deps.turn_records.write(turn_rows.complete_turn_of, logical_source_event_ids)

    runner = _RecordingResponseRunner(runtime=runtime, answered=_answered)
    gateway = _RecordingDeliveryGateway(answered=_answered)
    gate_batches: list[PreparedTurn] = []
    ignored_dispatch_sources: list[tuple[str, ...]] = []
    retried_dispatch_sources: list[tuple[str, ...]] = []

    async def _settle_ignored_dispatch_sources(source_event_ids: tuple[str, ...]) -> None:
        ignored_dispatch_sources.append(source_event_ids)

    async def _dispatch_source_is_terminal(_source_event_id: str) -> bool:
        return False

    def _retry_dispatch_sources(_room_id: str, source_event_ids: tuple[str, ...]) -> None:
        retried_dispatch_sources.append(source_event_ids)

    async def _recover_config_confirmation_setup(_room_id: str, _preview_event_id: str) -> bool:
        return False

    visible_responses = VisibleResponseReconciler(
        VisibleResponseReconcilerDeps(
            runtime=runtime,
            logger=logger,
            response_sender=matrix_id.full_id,
            turn_store=turn_store,
            delivery_gateway=cast("DeliveryGateway", gateway),
            settle_ignored_sources=_settle_ignored_dispatch_sources,
            replies=ReplyRuntime(
                store=EventJournalStore.open_sqlite(storage_path / "replies.db").principal(
                    journal_principal_id(agent_name, matrix_id.full_id),
                ),
                entity_name=agent_name,
                generation="test-runtime",
                retry_sources=lambda _room_id, _event_ids: None,
                approval_ended=lambda _ended: None,
                reply_stopped=no_reply_jobs,
            ),
        ),
    )
    command_executor = CommandTurnExecutor(
        CommandTurnExecutorDeps(
            receipt_order=AsyncMock(),
            runtime=runtime,
            logger=logger,
            runtime_paths=runtime_paths,
            agent_name=agent_name,
            normalizer=normalizer,
            turn_policy=cast("TurnPolicy", policy),
            turn_store=turn_store,
            visible_responses=visible_responses,
            recover_config_confirmation_setup=_recover_config_confirmation_setup,
            controller_identity=lambda _entity_name: (_ for _ in ()).throw(
                AssertionError("status must not resolve the controller identity"),
            ),
        ),
    )

    ingress_validator = IngressValidator(
        IngressValidatorDeps(
            runtime=runtime,
            runtime_paths=runtime_paths,
            agent_name=agent_name,
            matrix_id=matrix_id,
            turn_store=turn_store,
            turn_policy=policy,
            settle_ignored_sources=_settle_ignored_dispatch_sources,
        ),
    )
    selections = InteractiveSelections(
        InteractiveSelectionsDeps(
            logger=logger,
            runtime_paths=runtime_paths,
            agent_name=agent_name,
            resolver=resolver,
            ingress=ingress_validator,
            response_runner=cast("ResponseRunner", runner),
            delivery_gateway=cast("DeliveryGateway", gateway),
            turn_store=turn_store,
            visible_responses=visible_responses,
            retry_dispatch_sources=_retry_dispatch_sources,
            settle_dispatch_sources=_settle_ignored_dispatch_sources,
            dispatch_source_is_terminal=_dispatch_source_is_terminal,
        ),
    )
    voice = VoiceIngress(
        VoiceIngressDeps(
            runtime=runtime,
            logger=logger,
            runtime_paths=runtime_paths,
            matrix_id=matrix_id,
            resolver=resolver,
            response_runner=cast("ResponseRunner", runner),
            delivery_gateway=cast("DeliveryGateway", gateway),
            readiness=VoiceReadiness(normalizer=normalizer, turn_store=turn_store, logger=logger),
            turn_policy=cast("TurnPolicy", policy),
            room_send_guard=ingress_validator.room_send_guard,
        ),
    )
    dispatcher = TurnDispatcher(
        TurnDispatchDeps(
            runtime=runtime,
            logger=logger,
            runtime_paths=runtime_paths,
            agent_name=agent_name,
            matrix_id=matrix_id,
            pending_turns=journal_principal,
            resolver=resolver,
            normalizer=normalizer,
            command_executor=command_executor,
            turn_policy=cast("TurnPolicy", policy),
            ingress_hook_runner=IngressHookRunner(hook_context=hook_context),
            response_runner=cast("ResponseRunner", runner),
            delivery_gateway=cast("DeliveryGateway", gateway),
            turn_store=turn_store,
            ingress=ingress_validator,
            visible_responses=visible_responses,
            retry_dispatch_sources=_retry_dispatch_sources,
            selections=selections,
            visible_voice_echo=VisibleVoiceEchoLifecycle(
                runtime=runtime,
                agent_name=agent_name,
                delivery_gateway=cast("DeliveryGateway", gateway),
                turn_store=turn_store,
                journal=journal_store,
            ),
        ),
    )

    async def _dispatch_batch(turn: PreparedTurn) -> None:
        gate_batches.append(turn)
        await dispatcher.handle_prepared_turn(turn)

    gate = CoalescingGate(
        dispatch_turn=_dispatch_batch,
        debounce_seconds=lambda: debounce_seconds,
        is_shutting_down=lambda: False,
        on_dispatch_failure=_retry_dispatch_sources,
    )
    ingress = TurnIngress(
        TurnIngressDeps(
            runtime=runtime,
            logger=logger,
            runtime_paths=runtime_paths,
            agent_name=agent_name,
            matrix_id=matrix_id,
            interactive_questions=cast("PrincipalStore", AsyncMock()),
            resolver=resolver,
            normalizer=normalizer,
            turn_policy=cast("TurnPolicy", policy),
            response_runner=cast("ResponseRunner", runner),
            delivery_gateway=cast("DeliveryGateway", gateway),
            turn_store=turn_store,
            coalescing_gate=gate,
            edit_regenerator=_UnusedEditRegenerator(),
            ingress=ingress_validator,
            visible_responses=visible_responses,
            dispatcher=dispatcher,
            selections=selections,
            voice=voice,
            semantic_consumer=lambda: None,
            claim_semantic_consumer=_claim_semantic_consumer,
            personal_room_command=_no_personal_room_command,
        ),
    )
    return _Harness(
        runtime=runtime,
        ingress=ingress,
        dispatcher=dispatcher,
        selections=selections,
        voice=voice,
        policy=policy,
        runner=runner,
        gateway=gateway,
        journal_store=journal_store,
        journal_principal=journal_principal,
        turn_store=turn_store,
        gate=gate,
        gate_batches=gate_batches,
        ignored_dispatch_sources=ignored_dispatch_sources,
        retried_dispatch_sources=retried_dispatch_sources,
    )


@pytest.fixture
def config(tmp_path: Path) -> Config:
    """Two-agent config bound to isolated runtime paths."""
    return bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General"),
                "research": AgentConfig(display_name="Research"),
            },
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )


def _entity_user_id(config: Config, entity_name: str) -> str:
    return entity_identity_registry(config, runtime_paths_for(config)).current_id(entity_name).full_id


def _room_with_members(config: Config, *entity_names: str, room_id: str = _ROOM_ID) -> nio.MatrixRoom:
    room = nio.MatrixRoom(room_id, _entity_user_id(config, entity_names[0]) if entity_names else _SENDER)
    room.add_member(_SENDER, _SENDER, None)
    for entity_name in entity_names:
        user_id = _entity_user_id(config, entity_name)
        room.add_member(user_id, user_id, None)
    return room


def _text_event(
    body: str,
    *,
    event_id: str = _EVENT_ID,
    thread_id: str | None = None,
    origin_server_ts: int = 1_000_000,
    sender: str = _SENDER,
) -> nio.RoomMessageText:
    content: dict[str, Any] = {"body": body, "msgtype": "m.text"}
    if thread_id is not None:
        content["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_id}
    return nio.RoomMessageText.from_dict(
        {
            "content": content,
            "event_id": event_id,
            "sender": sender,
            "origin_server_ts": origin_server_ts,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )


def _emote_event(
    body: str,
    *,
    event_id: str = _EVENT_ID,
    origin_server_ts: int = 1_000_000,
) -> nio.RoomMessageEmote:
    """Return one `/me` message: an ordinary user turn written in third person."""
    return cast(
        "nio.RoomMessageEmote",
        nio.RoomMessageEmote.from_dict(
            {
                "content": {"body": body, "msgtype": "m.emote"},
                "event_id": event_id,
                "sender": _SENDER,
                "origin_server_ts": origin_server_ts,
                "room_id": _ROOM_ID,
                "type": "m.room.message",
            },
        ),
    )


def _image_event(*, event_id: str) -> nio.RoomMessageImage:
    return cast(
        "nio.RoomMessageImage",
        nio.RoomMessageImage.from_dict(
            {
                "content": {
                    "body": "photo.jpg",
                    "info": {"mimetype": "image/jpeg"},
                    "msgtype": "m.image",
                    "url": "mxc://localhost/photo",
                },
                "event_id": event_id,
                "sender": _SENDER,
                "origin_server_ts": 1_000_000,
                "room_id": _ROOM_ID,
                "type": "m.room.message",
            },
        ),
    )


def _managed_file_event(
    config: Config,
    *,
    event_id: str,
    thread_id: str,
    sender_name: str = "general",
) -> nio.RoomMessageFile:
    """Return an unmentioned threaded file event authored by a managed agent."""
    return cast(
        "nio.RoomMessageFile",
        nio.RoomMessageFile.from_dict(
            {
                "event_id": event_id,
                "sender": _entity_user_id(config, sender_name),
                "origin_server_ts": 1_000,
                "room_id": _ROOM_ID,
                "type": "m.room.message",
                "content": {
                    "msgtype": "m.file",
                    "body": "response.md",
                    "filename": "response.md",
                    "url": "mxc://localhost/managed-attachment",
                    "info": {"mimetype": "text/markdown"},
                    "m.relates_to": {
                        "rel_type": "m.thread",
                        "event_id": thread_id,
                        "is_falling_back": True,
                        "m.in_reply_to": {"event_id": thread_id},
                    },
                },
            },
        ),
    )


def _obligation_runner(
    harness: _Harness,
    *,
    tracking_path: Path,
    matrix_user_id: str,
    entity_name: str,
    room: nio.MatrixRoom,
) -> JournalDispatcher:
    async def noop(_room: nio.MatrixRoom, _event: nio.Event) -> None:
        pass

    store = EventJournalStore.open_sqlite(tracking_path / "event_journal.db")
    return JournalDispatcher(
        store=store.principal(journal_principal_id(entity_name, matrix_user_id)),
        callbacks=JournalCallbacks(
            on_message=harness.ingress.handle_text_event,
            on_media=harness.ingress.handle_media_event,
            on_reaction=cast("Any", noop),
            on_approval=cast("Any", noop),
            on_room_lifecycle=cast("Any", noop),
            on_redaction=cast("Any", noop),
            on_approval_continuation=AsyncMock(return_value=None),
            source_has_live_owner=harness.gate.has_pending_source_event,
            turn_has_live_claim=harness.turn_store.has_live_turn_claim,
            replies_ended=lambda _reply_ids: None,
            on_runtime_source=AsyncMock(),
            on_job_cancel=AsyncMock(),
        ),
        room_for_id=lambda _room_id: room,
        sender_is_managed=lambda sender: sender == matrix_user_id,
    )


async def _settle_dispatcher(harness: _Harness, dispatcher: JournalDispatcher) -> None:
    """Drive test-owned response tasks and honor retry cooldowns until journal settlement."""
    async with asyncio.timeout(5):
        while await dispatcher.store.unsettled_event_ids():
            await dispatcher.drain_once()
            await harness.gate.drain_all()
            await harness.runner.settle_inbox_responses()
            await asyncio.sleep(0.01)


def _router_relay_event(
    config: Config,
    *,
    event_id: str,
    original_event_id: str,
    body: str,
    origin_server_ts: int,
) -> nio.RoomMessageText:
    """Build one trusted router relay that explicitly replies to its human source."""
    return nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": body,
                "msgtype": "m.text",
                constants.ORIGINAL_SENDER_KEY: _SENDER,
                constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                "m.relates_to": {
                    "rel_type": "m.thread",
                    "event_id": _THREAD_ROOT,
                    "m.in_reply_to": {"event_id": original_event_id},
                },
            },
            "event_id": event_id,
            "sender": _entity_user_id(config, ROUTER_AGENT_NAME),
            "origin_server_ts": origin_server_ts,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )


def _skip_logs(logs: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Return each logged skip of an older message as its event ID and thread."""
    return [
        (log["skipped_event_id"], log["thread_id"]) for log in logs if log["event"].startswith("Skipping older message")
    ]


@asynccontextmanager
async def _hold_thread_response(lifecycle: ResponseLifecycleCoordinator, *, sender: str) -> AsyncIterator[None]:
    """Keep a real lifecycle turn running in the root's thread."""
    envelope = request_envelope(room_id=_ROOM_ID, thread_id=_THREAD_ROOT, reply_to_event_id="$reply", user_id=sender)
    started, release = asyncio.Event(), asyncio.Event()

    async def reply() -> Owned:
        started.set()
        await release.wait()
        return Owned()

    task = asyncio.create_task(
        lifecycle.run_locked_response(
            target=envelope.target,
            response_envelope=envelope,
            pipeline_timing=None,
            locked_operation=reply,
        ),
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        yield
    finally:
        release.set()
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True], ids=["fifo", "process-shutdown"])
async def test_room_root_hands_off_while_its_thread_lock_is_busy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    shutdown: bool,
) -> None:
    """The gate finishes while the inbox still owns a response waiting in FIFO order on the thread lock."""
    config = _single_agent_config(tmp_path, "thread")
    harness = _build_harness(config, tmp_path)
    bot = _bot(tmp_path / "runner", journal_store=harness.journal_store)
    runner = runner_for(replace(unwrap_extracted_collaborator(bot._response_runner).deps, runtime=harness.runtime))
    _replace_harness_deps(harness, response_runner=runner)
    room = _room_with_members(config, "general")
    root = _text_event("@general inspect this", event_id=_THREAD_ROOT)
    await harness.journal_principal.admit(_inbound_event(room.room_id, root, EventKind.MESSAGE, EventClass.ACTIONABLE))
    lifecycle = runner.lifecycle_coordinator
    executed: list[str] = []

    async def respond(request: ResponseRequest, **_kwargs: object) -> Owned:
        if request.on_lifecycle_lock_acquired is not None:
            request.on_lifecycle_lock_acquired()
        executed.append(request.response_envelope.source_event_id)
        return Owned()

    monkeypatch.setattr(runner, "_run_locked_turn", respond)
    follower = None
    drain: asyncio.Task[CoalescingDrainResult] | None = None
    try:
        async with _hold_thread_response(lifecycle, sender="@other:localhost"):
            await harness.ingress.handle_text_event(room, root)
            drain = asyncio.create_task(harness.gate.drain_all())
            assert (await asyncio.wait_for(asyncio.shield(drain), timeout=SETTLE_TIMEOUT_SECONDS)).completed
            assert not harness.gate._root_dispatches
            assert runner.inbox.has_live_inbox_response(root.event_id)
            assert harness.turn_store.has_live_turn_claim(root.event_id)
            assert harness.runtime.response_admission_gate.in_flight_response_count == 1
            assert executed == []
            if shutdown:
                runner.inbox.begin_process_shutdown()
                assert await runner.inbox.finish_process_shutdown_recovery(timeout_seconds=SETTLE_TIMEOUT_SECONDS)
                assert not runner.inbox.has_live_inbox_response(root.event_id)
                assert await harness.journal_principal.is_pending(root.event_id)
            else:
                follower = await lifecycle.reserve_response_lifecycle(
                    request_envelope(room_id=_ROOM_ID, thread_id=_THREAD_ROOT, reply_to_event_id="$later"),
                )
        if follower is not None:
            await asyncio.wait_for(follower.wait_until_acquired(), timeout=SETTLE_TIMEOUT_SECONDS)
            executed.append("$later")
    finally:
        if follower is not None:
            await follower.release()
        if drain is not None:
            await drain
        await runner.inbox.drain_inbox_responses()
        await harness.journal_store.close()

    await asyncio.wait_for(lifecycle.wait_for_thread_idle(room.room_id, _THREAD_ROOT), timeout=SETTLE_TIMEOUT_SECONDS)
    assert executed == ([] if shutdown else [root.event_id, "$later"])
    assert not harness.turn_store.has_live_turn_claim(root.event_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("history_degraded", [False, True])
async def test_replayed_turn_is_rejected_before_policy_and_compacted(
    config: Config,
    tmp_path: Path,
    history_degraded: bool,
) -> None:
    """A turn superseded by a newer unresponded requester message never reaches policy.

    The dispatch replay guard must consume the exact callback obligation without
    recording a turn, evaluating policy, or sending anything, and the log says
    which message it skipped.
    """
    harness = _build_harness(config, tmp_path)
    await _serve_newer_requester_message(harness, config, history_degraded=history_degraded)
    room = _room_with_members(config, "general")
    event = _text_event("older superseded message", thread_id=_THREAD_ROOT, origin_server_ts=1_000_000)

    with capture_logs() as logs:
        await harness.deliver(room, event)

    assert harness.policy.plan_turn_calls == 0
    assert harness.runner.requests == []
    assert harness.gateway.sent == []
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id) is False
    assert harness.ignored_dispatch_sources == [(event.event_id,)]
    assert _skip_logs(logs) == [(event.event_id, _THREAD_ROOT)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "history_degraded"),
    [
        ("transcript", False),
        ("transcript", True),
        ("raw-audio-fallback", False),
        ("raw-audio-fallback", True),
        ("voice-then-text-batch", False),
    ],
)
async def test_older_voice_turn_reaches_policy_despite_newer_text(
    config: Config,
    tmp_path: Path,
    kind: str,
    history_degraded: bool,
) -> None:
    """Only the turn that owns the older voice note can post its transcript and handle its source."""
    coalesced = kind == "voice-then-text-batch"
    transcribed = kind != "raw-audio-fallback"
    harness = _build_harness(config, tmp_path)
    await _serve_newer_requester_message(harness, config, history_degraded=history_degraded)
    room = _room_with_members(config, "general")
    event = _thread_upload_event("m.audio", event_id="$voice:localhost", origin_server_ts=1_999_000)
    assert isinstance(event, nio.RoomMessageAudio)
    body = "Can you check this?" if transcribed else "upload"
    prompt = f"{constants.VOICE_PREFIX}{body}"
    voice_flag = constants.VOICE_TRANSCRIPT_KEY if transcribed else constants.VOICE_RAW_AUDIO_FALLBACK_KEY
    content = {
        "body": prompt,
        "msgtype": "m.text",
        "m.relates_to": event.source["content"]["m.relates_to"],
        constants.ORIGINAL_SENDER_KEY: _SENDER,
        constants.SOURCE_KIND_KEY: VOICE_SOURCE_KIND,
        voice_flag: True,
    }
    if coalesced:
        content[constants.SUBMISSION_CONTENT_KEY] = {"id": "voice-batch", "more": True}
    await harness.turn_store.record_prepared_voice(
        _ROOM_ID,
        event.event_id,
        PreparedVoiceSource.from_content(prompt, content, thread_id=_THREAD_ROOT, coalescing_thread_id=_THREAD_ROOT),
    )

    source_ids = (event.event_id,)
    with capture_logs() as logs:
        await harness.ingress.handle_media_event(room, event)
        if coalesced:
            caption = _text_event(
                "About the new schedule",
                event_id="$caption:localhost",
                thread_id=_THREAD_ROOT,
                origin_server_ts=1_999_001,
            )
            caption.source["content"][constants.SUBMISSION_CONTENT_KEY] = {"id": "voice-batch", "more": False}
            await harness.ingress.handle_text_event(room, caption)
            source_ids += (caption.event_id,)
        await harness.gate.drain_all()
        await harness.runner.settle_inbox_responses()

    [batch] = harness.gate_batches
    assert batch.handled_turn.source_event_ids == source_ids
    assert batch.event.event_id == source_ids[-1]
    assert _skip_logs(logs) == []
    assert harness.policy.plan_turn_calls == 1
    [request] = harness.runner.requests
    assert tuple(prompt.logical_event_id for prompt in request.eligible_prompts) == (
        source_ids[1:] if coalesced else ()
    )
    assert harness.ignored_dispatch_sources == []
    assert await harness.turn_store.handled_among(_ROOM_ID, source_ids) == frozenset(source_ids)
    if transcribed:
        [echo] = harness.gateway.sent
        assert echo.target.reply_to_event_id == event.event_id
        assert echo.response_text == prompt
        assert echo.extra_content is not None
        assert echo.extra_content[constants.VISIBLE_ROUTER_VOICE_ECHO_KEY] is True
        assert echo.extra_content[constants.VOICE_SOURCE_EVENT_ID_KEY] == event.event_id
    else:
        assert harness.gateway.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("history_degraded", [False, True])
@pytest.mark.parametrize("control", ["/goal resume", "/goal inspect"])
async def test_goal_control_precedes_pending_requester_followup(
    config: Config,
    tmp_path: Path,
    control: str,
    *,
    history_degraded: bool,
) -> None:
    """A later pending message must not absorb a goal control in either supersession guard."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    goals = harness.runtime.orchestrator.event_journal_store().goals
    goal = await goals.start(
        room.room_id,
        _THREAD_ROOT,
        owner_entity="general",
        owner_entity_kind="agent",
        requester_id=_SENDER,
        objective="watch",
        invocation="original",
        reply_id="original",
    )
    assert goal
    assert await goals.change(goal, "wait", "pending")
    earlier = _text_event(control, thread_id=_THREAD_ROOT)
    await harness.journal_principal.admit(_inbound_event(_ROOM_ID, earlier, EventKind.MESSAGE, EventClass.ACTIONABLE))
    newer = await _serve_newer_requester_message(harness, config, history_degraded=history_degraded)
    assert isinstance(newer, nio.RoomMessageText)
    await harness.deliver(room, earlier)
    await harness.deliver(room, newer)
    assert [request.reply_to_event_id for request in harness.runner.requests] == [earlier.event_id, newer.event_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("history_degraded", [False, True])
async def test_a_superseded_turn_whose_reply_keeps_it_runs(
    config: Config,
    tmp_path: Path,
    history_degraded: bool,
) -> None:
    """A reply that refuses the supersede, as one whose turn's newer message still waits to replay, has the turn run.

    Nothing logs the turn as skipped.
    """
    harness = _build_harness(config, tmp_path)
    harness.gateway.supersede_result = False
    await _serve_newer_requester_message(harness, config, history_degraded=history_degraded)
    room = _room_with_members(config, "general")
    event = _text_event("older superseded message", thread_id=_THREAD_ROOT, origin_server_ts=1_000_000)

    with capture_logs() as logs:
        await harness.deliver(room, event)

    assert harness.policy.plan_turn_calls == 1
    assert harness.ignored_dispatch_sources == []
    assert _skip_logs(logs) == []


def _thread_upload_event(msgtype: str, *, event_id: str, origin_server_ts: int) -> nio.Event:
    """Return one upload in the thread as it arrives, mentioning nobody: a voice note for ``m.audio``."""
    event = nio.Event.parse_event(
        {
            "content": {
                "body": "upload",
                "msgtype": msgtype,
                "url": "mxc://localhost/upload",
                "m.relates_to": {"rel_type": "m.thread", "event_id": _THREAD_ROOT},
            },
            "event_id": event_id,
            "sender": _SENDER,
            "origin_server_ts": origin_server_ts,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )
    assert isinstance(event, nio.Event)
    return event


def _serve_degraded_history(harness: _Harness) -> None:
    # A read that must still refetch a revision cannot prove that no newer message exists.
    reader = harness.ingress.deps.resolver.deps.conversation_reader
    reader.read.return_value = reader.read_strict.return_value = ConversationPage(
        messages=(),
        refresh_pending=(RefreshRequest(_ROOM_ID, _THREAD_ROOT, "$withheld:localhost", "$withheld:localhost", 1, 1),),
        next_cursor=None,
    )


async def _serve_newer_requester_message(
    harness: _Harness,
    config: Config,
    *,
    mentions: str | None = None,
    voice: bool = False,
    history_degraded: bool = False,
    transcribed: bool = True,
    upload_before: bool = False,
) -> nio.Event:
    """Admit one newer requester message to the journal and serve it as this thread's history.

    ``mentions`` names the one entity it mentions, or None for nobody. A voice
    note mentions nobody itself; the transcript ingress stored for it names
    whom it addresses. ``upload_before`` puts an image that mentions nobody
    just before the message, as its caption. A degraded read lets only the
    journal prove the newer messages exist.
    """
    content: dict[str, Any] = {
        "body": "what do you think?" if mentions is None else f"@{mentions} what do you think?",
        "msgtype": "m.text",
        "m.relates_to": {"rel_type": "m.thread", "event_id": _THREAD_ROOT},
    }
    if mentions is not None:
        content["m.mentions"] = {"user_ids": [_entity_user_id(config, mentions)]}
    newer: nio.Event
    if voice:
        newer = _thread_upload_event("m.audio", event_id="$newer:localhost", origin_server_ts=2_000_000)
        if transcribed:
            await harness.turn_store.record_prepared_voice(
                _ROOM_ID,
                newer.event_id,
                PreparedVoiceSource.from_content(content["body"], content, thread_id=_THREAD_ROOT),
            )
    else:
        newer = _text_event("", event_id="$newer:localhost", thread_id=_THREAD_ROOT, origin_server_ts=2_000_000)
        newer.source["content"] = content
    events = [newer]
    if upload_before:
        events.insert(0, _thread_upload_event("m.image", event_id="$upload:localhost", origin_server_ts=1_500_000))
    for event in events:
        kind = EventKind.MESSAGE if isinstance(event, nio.RoomMessageText) else EventKind.MEDIA
        await harness.journal_principal.admit(_inbound_event(_ROOM_ID, event, kind, EventClass.ACTIONABLE))
    if history_degraded:
        _serve_degraded_history(harness)
    else:
        _serve_conversation(
            harness,
            [
                make_visible_message(
                    sender=_SENDER,
                    body=event.source["content"]["body"],
                    event_id=event.event_id,
                    timestamp=event.server_timestamp,
                    content=event.source["content"],
                )
                for event in events
            ],
        )
    return newer


async def _admit_prompt(
    harness: _Harness,
    room: nio.MatrixRoom,
    event: nio.Event,
    *,
    kind: EventKind = EventKind.MESSAGE,
) -> None:
    await harness.journal_principal.admit(
        _inbound_event(_ROOM_ID, event, kind, EventClass.ACTIONABLE),
        _projected_event(_ROOM_ID, event, kind, self_sender=room.own_user_id),
    )


async def _answer_prompt(harness: _Harness, event: nio.RoomMessageText, *, thread_id: str) -> None:
    await answer_journal_source(
        harness.journal_principal,
        prompt=EligiblePrompt(event.event_id, event.event_id, event.event_id, _SENDER, None, event.server_timestamp),
        room_id=_ROOM_ID,
        thread_id=thread_id,
    )


def _wire_source_settlement(
    harness: _Harness,
    room: nio.MatrixRoom,
    before_write: Callable[[], Awaitable[None]],
) -> asyncio.Event:
    """Wire real ignored-source settlement, with a checkpoint inside an accepted journal write."""
    released = asyncio.Event()
    principal = harness.journal_principal

    async def settle_many(source_ids: tuple[str, ...]) -> tuple[str, ...]:
        async def accepted_write() -> tuple[str, ...]:
            await before_write()
            return await principal.settle_many(source_ids)

        # The write queue finishes accepted writes before unwinding a cancelled caller.
        return await run_coroutine_until_complete(accepted_write())

    journal_dispatcher = JournalDispatcher(
        store=MagicMock(spec=PrincipalStore, wraps=principal, settle_many=AsyncMock(side_effect=settle_many)),
        callbacks=MagicMock(spec=JournalCallbacks, replies_ended=lambda _ended: released.set()),
        room_for_id=lambda _room_id: room,
    )
    visible = harness.dispatcher.deps.visible_responses
    visible.deps = replace(
        visible.deps,
        settle_ignored_sources=journal_dispatcher.settle_intentionally_ignored_turn_sources,
    )
    return released


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_at", ["before-settlement", "during-settlement", "after-settlement"])
async def test_orderly_shutdown_recovers_locked_supersession_without_a_reply(tmp_path: Path, cancel_at: str) -> None:
    """Shutdown can trust locked supersession after it settled the only source, even without a FINAL delivery."""
    config = _single_agent_config(tmp_path, "thread")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    older = _text_event("@general earlier prompt", event_id=_THREAD_ROOT)
    newer = _text_event("follow up", event_id="$answered", thread_id=_THREAD_ROOT, origin_server_ts=2_000_000)
    at_cancellation, release_write = asyncio.Event(), asyncio.Event()

    async def before_write() -> None:
        if cancel_at == "during-settlement":
            at_cancellation.set()
            await release_write.wait()

    released = _wire_source_settlement(harness, room, before_write)

    async def lookup_approval(source_event_id: str) -> None:
        assert source_event_id == older.event_id
        if cancel_at == "before-settlement" or (cancel_at == "after-settlement" and released.is_set()):
            at_cancellation.set()
            await asyncio.Event().wait()

    bot = _bot(tmp_path / "runner", journal_store=harness.journal_store)
    deps = unwrap_extracted_collaborator(bot._response_runner).deps
    approval_store = MagicMock(
        spec=type(deps.approval_store),
        approval_continuation_for_source=AsyncMock(side_effect=lookup_approval),
    )
    runner = runner_for(replace(deps, runtime=harness.runtime, approval_store=approval_store))
    _replace_harness_deps(harness, response_runner=runner)
    try:
        await _admit_prompt(harness, room, older)
        async with _hold_thread_response(runner.lifecycle_coordinator, sender="@other:localhost"):
            await harness.ingress.handle_text_event(room, older)
            assert (await asyncio.wait_for(harness.gate.drain_all(), timeout=2)).completed
            [task] = runner.inbox._inbox_response_tasks
            record = await harness.turn_store.get_turn_record(older.event_id)
            assert record is not None
            # The newer answer arrives while the old response waits for the lifecycle lock.
            await _admit_prompt(harness, room, newer)
            await _answer_prompt(harness, newer, thread_id=_THREAD_ROOT)

        await asyncio.wait_for(at_cancellation.wait(), timeout=2)
        runner.inbox.begin_process_shutdown()
        release_write.set()
        assert await runner.inbox.finish_process_shutdown_recovery(timeout_seconds=1)
        assert task.cancelled()
        settled = cancel_at != "before-settlement"
        state = await harness.journal_principal.response_recovery_state(record)
        assert state.pending_sources == (not settled,)
        assert (state.reply, state.final_delivery) == (None, None)
        assert await harness.turn_store.response_recovery_ready(record) is not settled
        assert released.is_set() is settled
    finally:
        release_write.set()
        if runner.inbox.has_live_inbox_response(older.event_id):
            runner.inbox.begin_process_shutdown()
            await runner.inbox.wait_for_source_owned_inbox_responses()
        await harness.journal_store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("settlement_fails", [False, True], ids=["refused", "failed"])
async def test_unsuccessful_locked_supersession_does_not_certify_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    settlement_fails: bool,
) -> None:
    """A refused or failed settlement still has to ask the strict recovery check."""
    config = _single_agent_config(tmp_path, "thread")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    older = _text_event("@general earlier prompt", event_id=_THREAD_ROOT)
    newer = _text_event("follow up", event_id="$answered", thread_id=_THREAD_ROOT, origin_server_ts=2_000_000)
    harness.runner.answers = False
    await _admit_prompt(harness, room, older)
    await harness.deliver(room, older)
    await _admit_prompt(harness, room, newer)
    await _answer_prompt(harness, newer, thread_id=_THREAD_ROOT)
    check_recovery = AsyncMock(return_value=False)
    monkeypatch.setattr(harness.turn_store, "response_recovery_ready", check_recovery)
    settle = AsyncMock(
        return_value=False,
        side_effect=RuntimeError("journal unavailable") if settlement_fails else None,
    )
    monkeypatch.setattr(harness.dispatcher.deps.visible_responses, "settle_superseded_turn", settle)

    [request] = harness.runner.requests
    assert request.try_supersede_before_claim is not None
    if settlement_fails:
        with pytest.raises(RuntimeError, match="journal unavailable"):
            await request.try_supersede_before_claim()
    else:
        assert not await request.try_supersede_before_claim()
    settle.assert_awaited_once()
    [check_proof] = harness.runner.recovery_proof_checks
    ready = check_proof()
    assert inspect.isawaitable(ready)
    assert await ready is False
    check_recovery.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("degraded", [False, True])
async def test_answered_follow_up_can_supersede_despite_the_pending_turn_guard(
    config: Config,
    tmp_path: Path,
    *,
    degraded: bool,
) -> None:
    """The locked answered-turn check works even with other runs queued or history degraded."""
    harness = _build_harness(config, tmp_path)
    harness.runner.answers = False
    if degraded:
        _serve_degraded_history(harness)
    room = _room_with_members(config, "general")
    older = _text_event("older question", thread_id=_THREAD_ROOT)
    newer = _text_event("follow up", event_id="$answered", thread_id=_THREAD_ROOT, origin_server_ts=2_000_000)
    await _admit_prompt(harness, room, older)
    await _admit_prompt(harness, room, newer)
    pending = make_pending_event(older, room, source_kind=MESSAGE_SOURCE_KIND)
    pending.admitted_thread_id = _THREAD_ROOT
    turn = build_prepared_turn(
        requester_coalescing_key(_ROOM_ID, _THREAD_ROOT, _SENDER),
        [pending],
        queues_other_run=lambda _: True,
    )

    assert await harness.dispatcher.dispatch_turn(turn)
    await harness.runner.settle_inbox_responses()
    [request] = harness.runner.requests
    assert request.try_supersede_before_claim is not None
    assert not harness.ignored_dispatch_sources
    await _answer_prompt(harness, newer, thread_id=_THREAD_ROOT)
    assert await request.try_supersede_before_claim()
    assert harness.ignored_dispatch_sources == [(older.event_id,)]


@pytest.mark.asyncio
@pytest.mark.parametrize("mixed", [False, True], ids=["singleton", "mixed-burst"])
async def test_promoted_upload_is_not_thread_prompt_evidence(config: Config, tmp_path: Path, *, mixed: bool) -> None:
    """Do not discard a mixed burst as a whole, but keep evidence for the root and caption it answers."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    ingress = harness.ingress.deps.ingress
    upload = _thread_upload_event("m.image", event_id="$upload:localhost", origin_server_ts=1_000_000)
    assert isinstance(upload, nio.RoomMessageImage)
    del upload.source["content"]["m.relates_to"]
    await _admit_prompt(harness, room, upload, kind=EventKind.MEDIA)
    pending = [
        make_pending_event(
            upload,
            room,
            source_kind=MEDIA_SOURCE_KIND,
            facts=ingress.classify(upload, source_kind=MEDIA_SOURCE_KIND, room_id=_ROOM_ID),
        ),
    ]
    expected: tuple[str, ...] = ()
    if mixed:
        root = _thread_upload_event("m.image", event_id=_THREAD_ROOT, origin_server_ts=1_000_001)
        assert isinstance(root, nio.RoomMessageImage)
        del root.source["content"]["m.relates_to"]
        caption = _text_event("Compare these", event_id="$caption:localhost", thread_id=_THREAD_ROOT)
        await _admit_prompt(harness, room, root, kind=EventKind.MEDIA)
        await _admit_prompt(harness, room, caption)
        root_pending = make_pending_event(
            root,
            room,
            source_kind=MEDIA_SOURCE_KIND,
            facts=ingress.classify(root, source_kind=MEDIA_SOURCE_KIND, room_id=_ROOM_ID),
        )
        caption_pending = make_pending_event(
            caption,
            room,
            source_kind=MESSAGE_SOURCE_KIND,
            facts=ingress.classify(caption, room_id=_ROOM_ID),
        )
        caption_pending.admitted_thread_id = _THREAD_ROOT
        pending.extend((root_pending, caption_pending))
        expected = (root.event_id, caption.event_id)
    key = requester_coalescing_key(_ROOM_ID, _THREAD_ROOT, _SENDER)
    turn = build_prepared_turn(key, pending, queues_other_run=nothing_else_queued)
    assert turn.handled_turn.is_coalesced is mixed
    assert not turn.all_sources_in_coalescing_thread
    newer = _text_event(
        "newer question",
        event_id="$answered:localhost",
        thread_id=_THREAD_ROOT,
        origin_server_ts=2_000_000,
    )
    await _admit_prompt(harness, room, newer)
    await _answer_prompt(harness, newer, thread_id=_THREAD_ROOT)

    assert await harness.dispatcher.dispatch_turn(turn)
    await harness.runner.settle_inbox_responses()

    assert harness.ignored_dispatch_sources == []
    [request] = harness.runner.requests
    assert request.sources.logical_source_event_ids == (upload.event_id, *expected)
    assert tuple(prompt.logical_event_id for prompt in request.eligible_prompts) == expected
    assert request.try_supersede_before_claim is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer_ts", "first_ts_known", "edited", "late", "superseded"),
    [
        pytest.param(2_000, True, False, None, False, id="between-sources"),
        pytest.param(3_000, True, False, None, False, id="same-time-as-newest"),
        pytest.param(3_001, True, False, None, True, id="after-both"),
        pytest.param(3_001, False, False, None, False, id="unknown-source-time"),
        pytest.param(2_000, True, True, None, False, id="before-selected-edit"),
        pytest.param(3_001, True, True, None, True, id="after-selected-edit"),
        pytest.param(3_001, True, False, "$last:localhost", False, id="late-batch-source"),
        pytest.param(3_001, True, True, "$edit:localhost", False, id="late-selected-edit"),
    ],
)
async def test_answered_turn_must_be_newer_than_every_coalesced_source(
    config: Config,
    tmp_path: Path,
    *,
    answer_ts: int,
    first_ts_known: bool,
    edited: bool,
    late: str | None,
    superseded: bool,
) -> None:
    """The locked replay check needs both authored and receipt order for the whole batch."""
    harness = _build_harness(config, tmp_path)
    harness.runner.answers = False
    room = _room_with_members(config, "general")
    first = _text_event(
        "newer prompt",
        event_id="$first:localhost",
        thread_id=_THREAD_ROOT,
        origin_server_ts=1_000 if edited else 3_000,
    )
    last = _text_event("older prompt", event_id="$last:localhost", thread_id=_THREAD_ROOT, origin_server_ts=1_000)
    incoming = [first, last]
    if edited:
        edit = _text_event("* corrected prompt", event_id="$edit:localhost", origin_server_ts=3_000)
        edit.source["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": first.event_id}
        edit.source["content"]["m.new_content"] = {"body": "corrected prompt", "msgtype": "m.text"}
        first.source["content"][content_keys.ROUTE_REVISION_KEY] = [edit.server_timestamp, edit.event_id]
        incoming.append(edit)
    pending = [
        make_pending_event(
            event,
            room,
            source_kind=MESSAGE_SOURCE_KIND,
            facts=harness.ingress.deps.ingress.classify(event, room_id=_ROOM_ID),
        )
        for event in (first, last)
    ]
    for source in pending:
        source.admitted_thread_id = _THREAD_ROOT
    if not first_ts_known:
        pending[0].event = replace(pending[0].event, server_timestamp=None)
    turn = build_prepared_turn(
        requester_coalescing_key(_ROOM_ID, _THREAD_ROOT, _SENDER),
        pending,
        queues_other_run=lambda _identity: True,
    )
    answered = _text_event(
        "answered prompt",
        event_id="$answered:localhost",
        thread_id=_THREAD_ROOT,
        origin_server_ts=answer_ts,
    )

    for event in incoming:
        if event.event_id != late:
            await _admit_prompt(harness, room, event)
    await _admit_prompt(harness, room, answered)
    await _answer_prompt(harness, answered, thread_id=_THREAD_ROOT)
    if late is not None:
        await _admit_prompt(harness, room, next(event for event in incoming if event.event_id == late))
    assert await harness.dispatcher.dispatch_turn(turn)
    await harness.runner.settle_inbox_responses()

    [request] = harness.runner.requests
    assert request.try_supersede_before_claim is not None
    assert not harness.ignored_dispatch_sources
    assert await request.try_supersede_before_claim() is superseded
    assert harness.ignored_dispatch_sources == ([(first.event_id, last.event_id)] if superseded else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("history_degraded", [False, True])
@pytest.mark.parametrize(
    ("newer", "answered"),
    [
        pytest.param({"mentions": "research"}, True, id="text-for-another-agent"),
        pytest.param({"mentions": "general"}, False, id="text-for-this-agent"),
        pytest.param({"mentions": "research", "voice": True}, True, id="voice-for-another-agent"),
        pytest.param({"mentions": "general", "voice": True}, False, id="voice-for-this-agent"),
        pytest.param(
            {"mentions": "general", "voice": True, "transcribed": False},
            True,
            id="voice-not-transcribed-yet",
        ),
        pytest.param(
            {"mentions": "research", "upload_before": True},
            True,
            id="upload-before-caption-for-another-agent",
        ),
    ],
)
async def test_only_a_newer_message_this_agent_answers_supersedes_a_replayed_turn(
    config: Config,
    tmp_path: Path,
    newer: dict[str, Any],
    answered: bool,
    history_degraded: bool,
) -> None:
    """Only a newer requester message known to be for this agent supersedes the older turn.

    This agent ignores a message for another agent and records no turn for it,
    so after a restart nothing would ever answer the older message it
    superseded. A voice note counts by its transcript, and one whose
    transcription a restart stopped could be for anyone. An upload that
    mentions nobody takes whom it addresses from the caption coalescing batches
    it with. The thread history and, when that read may have missed messages,
    the journal's pending events must agree.
    """
    harness = _build_harness(config, tmp_path)
    await _serve_newer_requester_message(harness, config, history_degraded=history_degraded, **newer)
    room = _room_with_members(config, "general", "research")
    event = _text_event("older message for general", thread_id=_THREAD_ROOT, origin_server_ts=1_000_000)
    event.source["content"]["m.mentions"] = {"user_ids": [_entity_user_id(config, "general")]}

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == (1 if answered else 0)
    assert harness.ignored_dispatch_sources == ([] if answered else [(event.event_id,)])


@pytest.mark.asyncio
@pytest.mark.parametrize("failing_read", ["prepared_voice_for_source", "handled_among"])
async def test_a_newer_message_that_cannot_be_judged_does_not_supersede_on_degraded_history(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_read: str,
) -> None:
    """A degraded-history replay acts only on proof, so a newer message whose transcript or outcome cannot be read lets the older turn run."""
    harness = _build_harness(config, tmp_path)
    newer = await _serve_newer_requester_message(harness, config, mentions="general", voice=True, history_degraded=True)
    read = getattr(harness.turn_store, failing_read)

    async def fail_for_newer(*args: object) -> object:
        if newer.event_id in cast("Collection[str]", args[-1]):
            msg = "disk I/O error"
            raise OSError(msg)
        return await read(*args)

    monkeypatch.setattr(harness.turn_store, failing_read, fail_for_newer)
    room = _room_with_members(config, "general", "research")
    event = _text_event("older message for general", thread_id=_THREAD_ROOT, origin_server_ts=1_000_000)
    event.source["content"]["m.mentions"] = {"user_ids": [_entity_user_id(config, "general")]}

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    assert harness.ignored_dispatch_sources == []
    assert harness.retried_dispatch_sources == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("voice", "mentions"), [(True, "research"), (False, None)])
async def test_a_newer_message_this_agent_already_settled_never_supersedes(
    config: Config,
    tmp_path: Path,
    voice: bool,
    mentions: str | None,
) -> None:
    """A newer message this agent already settled without answering cannot answer the older turn.

    A graceful restart settles a queued voice note for another agent as ignored
    before the older turn replays, and turn retention then drops its transcript,
    so the note no longer says whom it addresses. A message that mentions nobody
    but that this agent skipped, as when another agent is chosen to answer it,
    looks like a message for this agent; only the journal knows it is settled.
    """
    harness = _build_harness(config, tmp_path)
    newer = await _serve_newer_requester_message(harness, config, mentions=mentions, voice=voice)
    await harness.journal_principal.settle(newer.event_id)
    await harness.turn_store.cleanup(unsettled_source_event_ids=frozenset())
    assert await harness.turn_store.prepared_voice_for_source(newer.event_id) is None
    room = _room_with_members(config, "general", "research")
    event = _text_event("older message for general", thread_id=_THREAD_ROOT, origin_server_ts=1_000_000)
    event.source["content"]["m.mentions"] = {"user_ids": [_entity_user_id(config, "general")]}

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    assert harness.ignored_dispatch_sources == []


@pytest.mark.asyncio
async def test_detached_response_hands_its_exact_sources_to_the_inbox_retry(config: Config, tmp_path: Path) -> None:
    """The detached response owner must hand its exact sources to the inbox, whose finish retry returns them."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("please answer", thread_id=_THREAD_ROOT)

    await harness.deliver(room, event)

    assert harness.runner.inbox_sources == [(_ROOM_ID, (event.event_id,))]


@pytest.mark.asyncio
async def test_a_replayed_turn_leaves_its_reply_to_the_claim(
    config: Config,
    tmp_path: Path,
) -> None:
    """A pending intent's reply is named by the reply's records when the turn claims it, not found by scanning Matrix."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("please recover", thread_id=_THREAD_ROOT)
    target = harness.ingress.deps.resolver.build_message_target(
        room_id=_ROOM_ID,
        thread_id=_THREAD_ROOT,
        reply_to_event_id=event.event_id,
        event_source=event.source,
    )
    pending_turn = harness.turn_store.attach_response_context(
        TurnRecord.create([event.event_id], completed=False),
        history_scope=harness.turn_store.response_history_scope(
            ResponseAction(kind="individual"),
            requester_user_id=_SENDER,
        ),
        conversation_target=target,
    )
    await harness.turn_store.record_pending_turn(pending_turn)

    with patch(
        "mindroom.visible_response_reconciliation.find_response_event_ids_via_room_messages",
    ) as find_response_event_ids:
        await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    assert harness.runner.requests[0].existing_event_id is None
    find_response_event_ids.assert_not_called()


@pytest.mark.asyncio
async def test_recovery_prefers_untracked_terminal_fallback_over_persisted_placeholder(
    config: Config,
    tmp_path: Path,
) -> None:
    """A hard crash after fallback send must adopt that terminal event, not its failed placeholder."""
    harness = _build_harness(config, tmp_path)
    visible_responses = harness.dispatcher.deps.visible_responses
    record = TurnRecord.create([_EVENT_ID], completed=False)
    target = MessageTarget.resolve(_ROOM_ID, None, _EVENT_ID)
    pending_turn, existing = await visible_responses.prepare_visible_delivery_turn(
        record,
        requester_id=_SENDER,
        target=target,
    )
    assert pending_turn is not None
    assert existing is None
    await harness.turn_store.record_placeholder(pending_turn, "$placeholder:localhost")

    with patch(
        "mindroom.visible_response_reconciliation.find_response_event_ids_via_room_messages",
        return_value=frozenset({"$fallback:localhost"}),
    ) as find_response_event_ids:
        prepared, recovered = await visible_responses.prepare_visible_delivery_turn(
            record,
            requester_id=_SENDER,
            target=target,
        )

    assert prepared is not None
    assert recovered == "$fallback:localhost"
    response_filter = find_response_event_ids.await_args.kwargs["response_source_filter"]
    assert response_filter({"content": {content_keys.STREAM_STATUS_KEY: content_keys.STREAM_STATUS_COMPLETED}})
    assert not response_filter(
        {
            "content": {
                content_keys.STREAM_STATUS_KEY: content_keys.STREAM_STATUS_COMPLETED,
                constants.VISIBLE_ROUTER_VOICE_ECHO_KEY: True,
            },
        },
    )


@pytest.mark.asyncio
async def test_response_intent_is_durable_before_any_matrix_response(config: Config, tmp_path: Path) -> None:
    """A restart can recognize incomplete work even if the first visible send wins the crash race."""
    harness = _build_harness(config, tmp_path)
    harness.runner.answers = False
    room = _room_with_members(config, "general")
    event = _text_event("please persist response intent")

    await harness.deliver(room, event)

    record = await harness.turn_store.get_turn_record(event.event_id)
    assert record is not None
    assert record.response_event_id is None
    assert record.completed is False


def _in_room(record: TurnRecord, room_id: str = _ROOM_ID) -> TurnRecord:
    """Give a seeded turn the conversation every runtime write names."""
    return replace(
        record,
        conversation_target=record.conversation_target
        or MessageTarget.resolve(room_id, None, record.source_event_ids[-1]),
    )


async def _redact(harness: _Harness, event_id: str, room_id: str) -> None:
    """Record a redaction as its admission does: once for the agent, applied to every login of it."""
    await harness.turn_store.deps.turn_records.backend.write(
        lambda transaction: journal.redact_for_agent(
            transaction,
            harness.turn_store.deps.turn_records.agent_name,
            room_id=room_id,
            event_id=event_id,
            receipt_order=0,
        ),
    )


@pytest.mark.asyncio
async def test_redacted_pending_turn_settles_deferred_source_before_response(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A redaction racing the pending-intent write must terminally settle its callback owner."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("redact before response")
    real_record_pending = harness.turn_store.record_pending_turn

    async def redact_then_record(turn_record: TurnRecord) -> turn_rows.PendingTurn | None:
        await _redact(harness, event.event_id, room.room_id)
        return await real_record_pending(turn_record)

    monkeypatch.setattr(harness.turn_store, "record_pending_turn", redact_then_record)

    await harness.deliver(room, event)

    assert harness.runner.requests == []
    assert harness.ignored_dispatch_sources == [(event.event_id,)]


@pytest.mark.asyncio
async def test_a_batch_source_deleted_during_its_pending_write_leaves_the_rest_owing_an_answer(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleting one message of a pending batch settles only it; the other answers as its own turn."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    events = [
        _text_event("first", event_id="$first:localhost"),
        _text_event("second", event_id="$second:localhost"),
    ]
    turn = build_prepared_turn(
        CoalescingKey(_ROOM_ID, None, RequesterCoalescingOwner(_SENDER)),
        [
            make_pending_event(event, room, source_kind=MESSAGE_SOURCE_KIND, requester_user_id=_SENDER)
            for event in events
        ],
        queues_other_run=nothing_else_queued,
    )
    real_record_pending = harness.turn_store.record_pending_turn

    async def redact_then_record(turn_record: TurnRecord) -> turn_rows.PendingTurn | None:
        await _redact(harness, events[0].event_id, room.room_id)
        return await real_record_pending(turn_record)

    monkeypatch.setattr(harness.turn_store, "record_pending_turn", redact_then_record)

    await harness.dispatcher.handle_prepared_turn(turn)

    assert harness.runner.requests == []
    assert harness.ignored_dispatch_sources == [(events[0].event_id,)]
    assert harness.retried_dispatch_sources == [(events[1].event_id,)]


@pytest.mark.asyncio
async def test_a_non_model_delivery_batch_with_a_deleted_source_leaves_the_rest_owing_an_answer(
    config: Config,
    tmp_path: Path,
) -> None:
    """A router relay or command over a batch settles only its deleted source; the other answers as its own turn."""
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    first, second = "$first:localhost", "$second:localhost"
    batch = TurnRecord.create([first, second], completed=False, requester_id=_SENDER)
    # The delivering dispatch holds the batch's claim until it ends.
    claim = await harness.turn_store.claim(batch)
    assert isinstance(claim, TurnClaim)
    await _redact(harness, first, _ROOM_ID)

    prepared = await harness.dispatcher.deps.visible_responses.prepare_visible_delivery_turn(
        batch,
        requester_id=_SENDER,
        target=MessageTarget.resolve(_ROOM_ID, None, second),
    )

    assert prepared == (None, None)
    assert harness.gateway.sent == []
    assert harness.ignored_dispatch_sources == [(first,)]
    assert harness.retried_dispatch_sources == [], "the survivor waits for the delivering dispatch's claim"
    claim.release()
    assert harness.retried_dispatch_sources == [(second,)]
    assert not await harness.turn_store.is_handled(_ROOM_ID, second)


@pytest.mark.asyncio
async def test_locked_coalesced_redaction_settles_every_suppressed_source(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The locked redaction check must release every physical source in a suppressed batch."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    mention = _entity_user_id(config, "general")
    relay_event_ids = ("$relay-one:localhost", "$relay-two:localhost")
    relay_events = [
        _router_relay_event(
            config,
            event_id=event_id,
            original_event_id=human_event_id,
            body=f"{mention} {body}",
            origin_server_ts=timestamp,
        )
        for event_id, human_event_id, body, timestamp in (
            (relay_event_ids[0], "$human-one:localhost", "first", 1_000_000),
            (relay_event_ids[1], "$human-two:localhost", "second", 1_000_001),
        )
    ]
    turn = build_prepared_turn(
        CoalescingKey(_ROOM_ID, _THREAD_ROOT, RequesterCoalescingOwner(_SENDER)),
        [
            make_pending_event(
                event,
                room,
                source_kind=TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                requester_user_id=_SENDER,
                payload_trusted=True,
                discovery_event_id=human_event_id,
            )
            for event, human_event_id in zip(
                relay_events,
                ("$human-one:localhost", "$human-two:localhost"),
                strict=True,
            )
        ],
        queues_other_run=nothing_else_queued,
    )
    real_generate_response = harness.runner.generate_response

    async def redact_before_locked_check(request: ResponseRequest) -> SourceFate:
        await _redact(harness, relay_event_ids[0], room.room_id)
        return await real_generate_response(request)

    monkeypatch.setattr(harness.runner, "generate_response", redact_before_locked_check)

    await harness.dispatcher.handle_prepared_turn(turn)
    await harness.runner.settle_inbox_responses()

    assert len(harness.runner.requests) == 1
    # No reply existed yet, so only the deleted source settles; the other answers as its own turn.
    assert harness.ignored_dispatch_sources == [(relay_event_ids[0],)]
    assert harness.retried_dispatch_sources == [(relay_event_ids[1],)]


@pytest.mark.asyncio
async def test_coalesced_router_relays_index_every_human_source_for_edit_lookup(
    config: Config,
    tmp_path: Path,
) -> None:
    """Every human source of coalesced relays must discover the shared response."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    mention = _entity_user_id(config, "general")
    relay_events = [
        _router_relay_event(
            config,
            event_id="$relay-one:localhost",
            original_event_id="$human-one:localhost",
            body=f"{mention} first",
            origin_server_ts=1_000_000,
        ),
        _router_relay_event(
            config,
            event_id="$relay-two:localhost",
            original_event_id="$human-two:localhost",
            body=f"{mention} second",
            origin_server_ts=1_000_001,
        ),
    ]
    batch = build_prepared_turn(
        CoalescingKey(_ROOM_ID, _THREAD_ROOT, RequesterCoalescingOwner(_SENDER)),
        [
            make_pending_event(
                event,
                room,
                source_kind=TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                requester_user_id=_SENDER,
                payload_trusted=True,
                discovery_event_id=human_event_id,
            )
            for event, human_event_id in zip(
                relay_events,
                ("$human-one:localhost", "$human-two:localhost"),
                strict=True,
            )
        ],
        queues_other_run=nothing_else_queued,
    )

    await harness.dispatcher.handle_prepared_turn(batch)
    await harness.runner.settle_inbox_responses()

    assert harness.runner.requests[0].sources == ResponseSources(
        pending_event_ids=("$relay-two:localhost", "$relay-one:localhost"),
        logical_source_event_ids=("$relay-one:localhost", "$relay-two:localhost"),
        discovery_event_ids=("$human-one:localhost", "$human-two:localhost"),
    )
    first_lookup = await harness.turn_store.get_turn_record("$human-one:localhost")
    second_lookup = await harness.turn_store.get_turn_record("$human-two:localhost")
    assert first_lookup is not None
    assert first_lookup == second_lookup
    assert first_lookup.source_event_ids == ("$relay-one:localhost", "$relay-two:localhost")
    assert first_lookup.discovery_event_ids == ("$human-one:localhost", "$human-two:localhost")
    assert first_lookup.source_event_metadata is not None
    assert first_lookup.source_event_metadata["$relay-one:localhost"].discovery_event_id == "$human-one:localhost"
    assert first_lookup.source_event_metadata["$relay-two:localhost"].discovery_event_id == "$human-two:localhost"


@pytest.mark.asyncio
async def test_single_router_relay_persists_human_prompt_ownership(config: Config, tmp_path: Path) -> None:
    """A routed singleton must retain the alias-to-relay prompt mapping for later edits."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    mention = _entity_user_id(config, "general")
    relay = _router_relay_event(
        config,
        event_id="$relay:localhost",
        original_event_id="$human:localhost",
        body=f"{mention} single",
        origin_server_ts=1_000_000,
    )
    batch = build_prepared_turn(
        CoalescingKey(_ROOM_ID, _THREAD_ROOT, RequesterCoalescingOwner(_SENDER)),
        [
            make_pending_event(
                relay,
                room,
                source_kind=TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                requester_user_id=_SENDER,
                payload_trusted=True,
                discovery_event_id="$human:localhost",
            ),
        ],
        queues_other_run=nothing_else_queued,
    )

    await harness.dispatcher.handle_prepared_turn(batch)
    await harness.runner.settle_inbox_responses()

    record = await harness.turn_store.get_turn_record("$human:localhost")
    assert record is not None
    assert record.source_event_metadata is not None
    assert record.source_event_metadata["$relay:localhost"].discovery_event_id == "$human:localhost"
    assert record.prompt_source_event_id("$human:localhost") == "$relay:localhost"


@pytest.mark.asyncio
async def test_router_relay_is_admitted_while_original_ingress_claim_is_active(
    config: Config,
    tmp_path: Path,
) -> None:
    """A human alias claim cannot veto its distinct physical router relay."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    original_event_id = "$human-active:localhost"
    relay = _router_relay_event(
        config,
        event_id="$relay-active:localhost",
        original_event_id=original_event_id,
        body=f"{_entity_user_id(config, 'general')} respond",
        origin_server_ts=1_000_000,
    )
    original_claim = await harness.turn_store.claim(TurnRecord.create([original_event_id], completed=False))
    assert isinstance(original_claim, TurnClaim)

    try:
        await harness.deliver(room, relay)
    finally:
        original_claim.release()

    assert len(harness.runner.requests) == 1
    metadata = harness.runner.requests[0].matrix_run_metadata
    assert metadata is not None
    assert metadata[run_metadata_keys.MATRIX_SOURCE_EVENT_IDS_METADATA_KEY] == ["$relay-active:localhost"]


@pytest.mark.asyncio
async def test_completed_router_alias_rejects_later_physical_relay(config: Config, tmp_path: Path) -> None:
    """A new relay event cannot replay a human source already completed through another relay."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    original_event_id = "$human-complete:localhost"
    await harness.turn_store.record_turn(
        TurnRecord.create(
            ["$relay-complete:localhost"],
            discovery_event_ids=[original_event_id],
            response_event_id="$response-complete:localhost",
        ),
        room_id=_ROOM_ID,
    )
    duplicate_relay = _router_relay_event(
        config,
        event_id="$relay-duplicate:localhost",
        original_event_id=original_event_id,
        body=f"{_entity_user_id(config, 'general')} duplicate",
        origin_server_ts=1_000_001,
    )

    await harness.deliver(room, duplicate_relay)

    assert harness.runner.requests == []
    assert await harness.turn_store.get_turn_record("$relay-duplicate:localhost") is None


@pytest.mark.asyncio
async def test_duplicate_router_relay_claim_settles_without_restart(config: Config, tmp_path: Path) -> None:
    """A relay blocked by the same human alias must not remain deferred without an owner."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    original_event_id = "$human-duplicate:localhost"
    mention = _entity_user_id(config, "general")
    first = _router_relay_event(
        config,
        event_id="$relay-one:localhost",
        original_event_id=original_event_id,
        body=f"{mention} first",
        origin_server_ts=1_000_000,
    )
    second = _router_relay_event(
        config,
        event_id="$relay-two:localhost",
        original_event_id=original_event_id,
        body=f"{mention} duplicate",
        origin_server_ts=1_000_001,
    )
    obligation_runner = _obligation_runner(
        harness,
        tracking_path=tmp_path / "dispatch-tracking",
        matrix_user_id=_entity_user_id(config, "general"),
        entity_name="general",
        room=room,
    )
    normalization_started = asyncio.Event()
    release_normalization = asyncio.Event()
    resolve_text_event = harness.ingress.deps.normalizer.resolve_text_event

    async def resolve_with_barrier(
        _normalizer: InboundTurnNormalizer,
        request: TextNormalizationRequest,
    ) -> PreparedIngress:
        if request.event.event_id == first.event_id:
            normalization_started.set()
            await release_normalization.wait()
        return await resolve_text_event(request)

    with patch.object(InboundTurnNormalizer, "resolve_text_event", new=resolve_with_barrier):
        await admit_dispatch_event(obligation_runner, room, first, EventKind.MESSAGE, EventClass.ACTIONABLE)
        first_dispatch = asyncio.create_task(obligation_runner.drain_once())
        await normalization_started.wait()
        await admit_dispatch_event(obligation_runner, room, second, EventKind.MESSAGE, EventClass.ACTIONABLE)
        assert not first_dispatch.done()
        release_normalization.set()
        await first_dispatch
        await obligation_runner.drain_once()

    await harness.gate.drain_all()
    await harness.runner.settle_inbox_responses()
    await obligation_runner.drain_once()

    obligation_runner.start()
    try:
        async with asyncio.timeout(5):
            while await obligation_runner.store.unsettled_event_ids():  # noqa: ASYNC110 - settlement has no event signal
                await asyncio.sleep(0.01)
    finally:
        await obligation_runner.stop()

    assert not await obligation_runner.store.is_pending(first.event_id)
    assert not await obligation_runner.store.is_pending(second.event_id)


@pytest.mark.asyncio
async def test_router_alias_claim_loser_defers_and_retries_after_failed_owner(config: Config, tmp_path: Path) -> None:
    """A relay losing its alias to a live owner defers without waiting, and returns to the journal once that owner exits."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    original_event_id = "$human-retry:localhost"
    active_claim = await harness.turn_store.claim(
        TurnRecord.create(["$failed-relay:localhost"], discovery_event_ids=[original_event_id], completed=False),
    )
    assert isinstance(active_claim, TurnClaim)
    event = _router_relay_event(
        config,
        event_id="$retry-relay:localhost",
        original_event_id=original_event_id,
        body=f"{_entity_user_id(config, 'general')} retry",
        origin_server_ts=1_000_000,
    )

    assert await harness.ingress.handle_text_event(room, event) is TurnDispatchOutcome.DEFERRED
    assert harness.turn_store.has_live_turn_claim(event.event_id), "the deferred relay still counts as owned"
    assert all(slot.released for slot in harness.gate.lanes.unsettled_slots()), "the loser gave its lane slot up"
    assert harness.retried_dispatch_sources == []
    active_claim.release()
    assert harness.retried_dispatch_sources == [(event.event_id,)]
    assert not harness.turn_store.has_live_turn_claim(event.event_id)

    # The journal runs the retried relay's callback again.
    assert await harness.ingress.handle_text_event(room, event) is TurnDispatchOutcome.DEFERRED
    await harness.gate.drain_all()
    await harness.runner.settle_inbox_responses()
    assert len(harness.runner.requests) == 1


@pytest.mark.asyncio
async def test_an_alias_contender_does_not_hold_its_room_lane_while_the_turn_it_lost_to_waits(
    config: Config,
    tmp_path: Path,
) -> None:
    """A duplicate relay whose original a waiting turn owns defers without blocking its room.

    The owner stands for a relay's turn held behind an approval. The journal
    still runs a later message in the same room, such as the approval decision,
    and the duplicate stays owned until the owner ends, then returns to the
    journal and is answered.
    """
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    mention = _entity_user_id(config, "general")
    original_event_id = "$human-held:localhost"
    held = await harness.turn_store.claim(
        TurnRecord.create(["$relay-held:localhost"], discovery_event_ids=[original_event_id], completed=False),
    )
    assert isinstance(held, TurnClaim)
    contender = _router_relay_event(
        config,
        event_id="$relay-contender:localhost",
        original_event_id=original_event_id,
        body=f"{mention} answer the relayed question",
        origin_server_ts=1_000_000,
    )
    later = _text_event(f"{mention} a later message", event_id="$later:localhost", origin_server_ts=1_000_001)
    dispatcher = _obligation_runner(
        harness,
        tracking_path=tmp_path / "dispatch-tracking",
        matrix_user_id=_entity_user_id(config, "general"),
        entity_name="general",
        room=room,
    )
    harness.turn_store.deps = replace(harness.turn_store.deps, retry_dispatch_sources=dispatcher.retry_turn_sources)
    await admit_dispatch_event(dispatcher, room, contender, EventKind.MESSAGE, EventClass.ACTIONABLE)
    await admit_dispatch_event(dispatcher, room, later, EventKind.MESSAGE, EventClass.ACTIONABLE)

    async with asyncio.timeout(5):
        await dispatcher.drain_once()
        await harness.gate.drain_all()
        await harness.runner.settle_inbox_responses()

    assert [batch.event.event_id for batch in harness.gate_batches] == [later.event_id]
    assert await dispatcher.store.is_pending(contender.event_id)
    assert harness.turn_store.has_live_turn_claim(contender.event_id)

    held.release()
    await _settle_dispatcher(harness, dispatcher)

    assert [batch.event.event_id for batch in harness.gate_batches] == [later.event_id, contender.event_id]
    assert len(harness.runner.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("refusal", ["live_claim_outside_the_batch", "alias_answered_meanwhile"])
async def test_a_refused_gate_exit_merge_returns_its_sources_to_the_journal_at_once(
    config: Config,
    tmp_path: Path,
    refusal: str,
) -> None:
    """A batch whose turn cannot be claimed hands its sources back at once instead of leaving them deferred."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    original_event_id = "$human-merge:localhost"
    relay = _router_relay_event(
        config,
        event_id="$relay-merge:localhost",
        original_event_id=original_event_id,
        body=f"{_entity_user_id(config, 'general')} respond",
        origin_server_ts=1_000_000,
    )
    outsider = None
    if refusal == "live_claim_outside_the_batch":
        message_claim = await harness.turn_store.claim(TurnRecord.create([relay.event_id], completed=False))
        outsider = await harness.turn_store.claim(
            TurnRecord.create(["$other-relay:localhost"], discovery_event_ids=[original_event_id], completed=False),
        )
        assert isinstance(outsider, TurnClaim)
    else:
        message_claim = await harness.turn_store.claim(
            TurnRecord.create([relay.event_id], discovery_event_ids=[original_event_id], completed=False),
        )
        # Another relay of the same original is answered while this batch waits.
        await harness.turn_store.record_turn(
            TurnRecord.create(["$other-relay:localhost"], discovery_event_ids=[original_event_id]),
            room_id=_ROOM_ID,
        )
    assert isinstance(message_claim, TurnClaim)
    turn = make_test_turn(
        room,
        relay,
        _SENDER,
        handled_turn=TurnRecord.create([relay.event_id], discovery_event_ids=[original_event_id], completed=False),
        claim=message_claim,
    )

    await harness.dispatcher.handle_prepared_turn(turn)

    assert harness.retried_dispatch_sources == [(relay.event_id,)]
    assert harness.runner.requests == []
    assert not harness.turn_store.has_live_turn_claim(relay.event_id)
    if outsider is not None:
        assert harness.turn_store.has_live_turn_claim(original_event_id), "the outside owner keeps its claim"
        outsider.release()


@pytest.mark.asyncio
@pytest.mark.parametrize("answered", [False, True])
async def test_a_relay_of_an_answered_original_is_settled_unless_it_was_answered_itself(
    config: Config,
    tmp_path: Path,
    *,
    answered: bool,
) -> None:
    """A relay whose original another relay answered is refused; only one not already answered settles as ignored."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    original_event_id = "$human-answered:localhost"
    await harness.turn_store.record_turn(
        TurnRecord.create(["$first-relay:localhost"], discovery_event_ids=[original_event_id]),
        room_id=_ROOM_ID,
    )
    if answered:
        await harness.turn_store.record_turn(TurnRecord.create(["$second-relay:localhost"]), room_id=_ROOM_ID)
    ticket = harness.ingress.reserve_prompt_ingress_order(room, _SENDER)

    try:
        outcome = await ticket.claim_turn(
            TurnRecord.create(["$second-relay:localhost"], discovery_event_ids=[original_event_id], completed=False),
        )
    finally:
        ticket.close()

    assert outcome is (TurnDispatchOutcome.DEFERRED if answered else TurnDispatchOutcome.INTENTIONALLY_IGNORED)
    assert not harness.turn_store.has_live_turn_claim("$second-relay:localhost")
    assert harness.retried_dispatch_sources == []


@pytest.mark.asyncio
async def test_a_selection_coalesced_with_another_message_is_refused(config: Config, tmp_path: Path) -> None:
    """An interactive selection only ever dispatches alone, as the barrier the gate makes of it."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    target = MessageTarget.resolve(room_id=room.room_id, thread_id=None, reply_to_event_id="$question:localhost")
    selection = PendingEvent(
        event=PreparedIngress(sender=_SENDER, event_id="$selection:localhost", body="", source={}),
        room=room,
        facts=_SELECTION_FACTS,
        selection=InteractiveSelectionDispatch(
            selection=InteractiveSelection(
                question_event_id="$question:localhost",
                question_text="Proceed?",
                selection_key="1",
                selected_label="Yes",
                selected_value="yes",
                thread_id=None,
            ),
            response_target=target,
        ),
    )
    message = PendingEvent(
        event=PreparedIngress(sender=_SENDER, event_id="$message:localhost", body="hello", source={}),
        room=room,
        facts=make_ingress_facts(_SENDER),
    )
    turn = build_prepared_turn(
        requester_coalescing_key(room.room_id, None, _SENDER),
        [message, selection],
        queues_other_run=nothing_else_queued,
    )

    with pytest.raises(ValueError, match="single FIFO barrier"):
        await harness.dispatcher.handle_prepared_turn(turn)

    assert harness.runner.inbox_tasks == []


@pytest.mark.asyncio
async def test_command_dispatch_keeps_the_alias_its_ingress_claimed(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A command dispatched past the gate keeps every event its ingress claimed, its discovery alias included."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    alias = "$placeholder:localhost"
    event = _text_event("!help", event_id="$command-alias:localhost")
    prepared = PreparedIngress(sender=_SENDER, event_id=event.event_id, body="!help", source=event.source)
    ticket = harness.ingress.reserve_prompt_ingress_order(room, _SENDER)
    assert (
        await ticket.claim_turn(TurnRecord.create([event.event_id], discovery_event_ids=[alias], completed=False))
        is None
    )
    alias_claimed_during_command: list[bool] = []

    async def execute_if_owned(**_kwargs: object) -> bool:
        alias_claimed_during_command.append(harness.turn_store.has_live_turn_claim(alias))
        return True

    monkeypatch.setattr(harness.dispatcher.deps.command_executor, "execute_if_owned", execute_if_owned)
    try:
        await harness.ingress._dispatch_command_control_input(
            room=room,
            dispatch_event=prepared,
            facts=harness.ingress.deps.ingress.classify(prepared, room_id=room.room_id),
            coalescing_thread_id=None,
            ticket=ticket,
        )
    finally:
        ticket.close()

    assert alias_claimed_during_command == [True]
    assert not harness.turn_store.has_live_turn_claim(alias)
    assert not harness.turn_store.has_live_turn_claim(event.event_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("handled_meanwhile", [False, True])
async def test_command_that_cannot_keep_its_claim_ends_as_its_refused_claim(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    handled_meanwhile: bool,
) -> None:
    """A command whose claim cannot merge ends its callback as a refused claim does, with no retry beside it.

    A retry would only reach the same refusal, and a retried source the callback also defers has no live owner, so
    the journal would reclaim it as a lost handoff.
    """
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("!help", event_id="$refused-command:localhost")

    async def refuse(claims: tuple[TurnClaim, ...], _turn_record: TurnRecord) -> None:
        for claim in claims:
            claim.release()
        if handled_meanwhile:
            await harness.turn_store.record_turn(TurnRecord.create([event.event_id]), room_id=room.room_id)

    execute_if_owned = AsyncMock(return_value=True)
    monkeypatch.setattr(harness.turn_store, "merge_claims", refuse)
    monkeypatch.setattr(harness.dispatcher.deps.command_executor, "execute_if_owned", execute_if_owned)

    outcome = await harness.ingress.handle_text_event(room, event)

    assert outcome is (TurnDispatchOutcome.DEFERRED if handled_meanwhile else TurnDispatchOutcome.INTENTIONALLY_IGNORED)
    assert harness.retried_dispatch_sources == []
    execute_if_owned.assert_not_awaited()
    assert not harness.turn_store.has_live_turn_claim(event.event_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("site", ["edit", "command_target_not_ready"])
async def test_a_late_reply_denial_at_ingress_settles_its_event_inside_the_fence(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    site: str,
) -> None:
    """An edit, or a command whose conversation is unresolved, refused by a later authorization settles under the fence."""
    harness = _build_harness(config, tmp_path, agent_name="general")
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    gate = harness.runtime.response_admission_gate
    if site == "edit":
        event = nio.RoomMessageText.from_dict(
            {
                "content": {
                    "body": "* edited",
                    "msgtype": "m.text",
                    "m.new_content": {"body": "edited", "msgtype": "m.text"},
                    "m.relates_to": {"rel_type": "m.replace", "event_id": "$original:localhost"},
                },
                "event_id": "$edit:localhost",
                "sender": _SENDER,
                "origin_server_ts": 1_000_001,
                "room_id": _ROOM_ID,
                "type": "m.room.message",
            },
        )
    else:
        event = _text_event("!help", event_id="$unplaced-command:localhost")

        async def unresolved(*_args: object) -> str | None:
            raise ThreadMembershipLookupError

        monkeypatch.setattr(harness.ingress.deps.resolver, "coalescing_thread_id", unresolved)
    # The first gate admits the sender; access is revoked before the decision that would act on it.
    decisions = iter([True])
    monkeypatch.setattr(
        harness.policy,
        "can_reply_to_sender_in_room",
        lambda *_args, **_kwargs: next(decisions, False),
    )
    settled: list[tuple[tuple[str, ...], int]] = []

    async def settle(event_ids: tuple[str, ...]) -> None:
        settled.append((event_ids, gate.in_flight_response_count))

    ingress = harness.ingress.deps.ingress
    _replace_harness_deps(harness, ingress=IngressValidator(replace(ingress.deps, settle_ignored_sources=settle)))

    outcome = await harness.ingress.handle_text_event(room, event)

    assert outcome is TurnDispatchOutcome.INTENTIONALLY_IGNORED
    assert settled == [((event.event_id,), 1)]
    assert harness.gateway.sent == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_not_ready_command_waits_for_reload_before_claiming_its_owner(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed lookup after precheck must wait for replacement access before saving a command owner."""
    with_responder_access(config, "general", users=[_SENDER])
    replacement = bind_runtime_paths(config.model_copy(deep=True), runtime_paths_for(config))
    with_responder_access(replacement, "general", users=[_OWNER])
    harness = _build_harness(config, tmp_path)
    room = _joined_room(config, "general")
    event = _text_event("!help", event_id="$unplaced-during-reload:localhost")
    event.source["content"]["m.mentions"] = {"user_ids": [room.own_user_id]}
    gate = harness.runtime.response_admission_gate
    journal = harness.runtime.orchestrator.event_journal_store()

    async def unresolved(*_args: object) -> str | None:
        assert gate.close_if_idle()  # Precheck passed; reload starts before the notice decision.
        raise ThreadMembershipLookupError

    monkeypatch.setattr(harness.ingress.deps.resolver, "coalescing_thread_id", unresolved)
    gate_wait_started = _observe_admission_wait(harness, monkeypatch)
    delivery = asyncio.create_task(harness.ingress.handle_text_event(room, event))
    try:
        await asyncio.wait_for(gate_wait_started.wait(), timeout=3)
        owner_while_closed = await journal.room_event_owner(room.room_id, event.event_id, "command")
        harness.runtime.orchestrator.config = replacement
    finally:
        gate.reopen()
        outcome = await asyncio.wait_for(delivery, timeout=3)

    assert owner_while_closed is None
    assert outcome is TurnDispatchOutcome.INTENTIONALLY_IGNORED
    assert await journal.room_event_owner(room.room_id, event.event_id, "command") is None
    assert harness.gateway.sent == []
    assert harness.ignored_dispatch_sources == [(event.event_id,)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_not_ready_command_with_late_membership_uncertainty_is_not_settled(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An admitted bot leaves a command unsettled when ownership awaits another candidate's membership."""
    with_responder_access(config, "general", users=[_SENDER])
    with_responder_access(config, "research", current_room_members=True)
    harness = _build_harness(config, tmp_path)
    room = _joined_room(config, "general", "research", requester=_SENDER)
    event = _text_event("!help", event_id="$unplaced-during-refresh:localhost")
    observer = make_matrix_client_mock(user_id=_entity_user_id(config, ROUTER_AGENT_NAME))
    observer.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[room.room_id])
    observer.joined_members.return_value = joined_members_response(room.room_id, _SENDER)
    memberships = harness.runtime.agent_reply_memberships
    runtime_paths = runtime_paths_for(config)
    await refresh_memberships(memberships, config, runtime_paths, observer)
    assert memberships.is_current_room_member(_SENDER, room.room_id, config, runtime_paths)

    async def unresolved(*_args: object) -> str | None:
        memberships.invalidate(config, reason="uncertain_sync_response")
        assert harness.policy.can_reply_to_sender_in_room(_SENDER, room.room_id)
        raise ThreadMembershipLookupError

    aims_command_at_me = harness.policy.aims_command_at_me
    admission_counts: list[int] = []

    async def observe_ownership_decision(*args: Any, **kwargs: Any) -> bool:  # noqa: ANN401
        admission_counts.append(harness.runtime.response_admission_gate.in_flight_response_count)
        return await aims_command_at_me(*args, **kwargs)

    monkeypatch.setattr(harness.ingress.deps.resolver, "coalescing_thread_id", unresolved)
    monkeypatch.setattr(harness.policy, "aims_command_at_me", observe_ownership_decision)

    with pytest.raises(ReplyMembershipPendingError):
        await harness.ingress.handle_text_event(room, event)

    assert admission_counts == [1]
    journal = harness.runtime.orchestrator.event_journal_store()
    assert await journal.room_event_owner(room.room_id, event.event_id, "command") is None
    assert harness.gateway.sent == []
    assert harness.ignored_dispatch_sources == []
    assert not harness.turn_store.has_live_turn_claim(event.event_id)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("mentioned", [False, True], ids=["unmentioned", "mentioned"])
async def test_not_ready_command_from_managed_speaker_needs_a_mention(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mentioned: bool,
) -> None:
    """A managed speaker writing for an admitted requester needs to name the responder, even on lookup failure."""
    with_responder_access(config, "general", users=[_SENDER])
    harness = _build_harness(config, tmp_path)
    room = _joined_room(config, "general", "research")
    event = _text_event("!help", sender=_entity_user_id(config, "research"))
    event.source["content"][constants.ACTING_REQUESTER_KEY] = _SENDER
    if mentioned:
        event.source["content"]["m.mentions"] = {"user_ids": [room.own_user_id]}
    monkeypatch.setattr(
        harness.ingress.deps.resolver,
        "coalescing_thread_id",
        AsyncMock(side_effect=ThreadMembershipLookupError),
    )

    outcome = await harness.ingress.handle_text_event(room, event)

    journal = harness.runtime.orchestrator.event_journal_store()
    expected_owner = room.own_user_id if mentioned else None
    assert outcome is TurnDispatchOutcome.INTENTIONALLY_IGNORED
    assert await journal.room_event_owner(room.room_id, event.event_id, "command") == expected_owner
    assert len(harness.gateway.sent) == int(mentioned)
    assert harness.ignored_dispatch_sources == ([] if mentioned else [(event.event_id,)])


@pytest.mark.asyncio
@pytest.mark.parametrize("target_absent", [True, False])
@pytest.mark.parametrize("agent_name", ["general", "research", ROUTER_AGENT_NAME])
async def test_command_target_not_ready_notice_comes_from_the_commands_owner(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent_name: str,
    *,
    target_absent: bool,
) -> None:
    """Only the bot a command is aimed at says its conversation is not resolved yet."""
    harness = _build_harness(config, tmp_path, agent_name=agent_name)
    names = ("general", ROUTER_AGENT_NAME) if target_absent else ("general", "research", ROUTER_AGENT_NAME)
    room = _room_with_members(config, *names)
    room.members_synced = True
    event = _text_event("@Research !help" if target_absent else "!help", event_id="$unplaced:localhost")
    if target_absent:
        event.source["content"]["m.mentions"] = {"user_ids": [_entity_user_id(config, "research")]}

    async def unresolved(*_args: object) -> str | None:
        raise ThreadMembershipLookupError

    monkeypatch.setattr(harness.ingress.deps.resolver, "coalescing_thread_id", unresolved)

    outcome = await harness.ingress.handle_text_event(room, event)

    assert outcome is TurnDispatchOutcome.INTENTIONALLY_IGNORED
    assert len(harness.gateway.sent) == (agent_name == "general" and not target_absent)


@pytest.mark.asyncio
async def test_selection_metadata_on_another_command_does_not_silence_its_not_ready_notice(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A model selection names a device only for `!model`: any other command keeps its owner and its notice."""
    harness = _build_harness(config, tmp_path)
    event = _text_event("!help", event_id="$unplaced:localhost")
    event.source["content"]["io.mindroom.model_selection"] = {
        "version": 1,
        "runtime_user_id": _entity_user_id(config, "research"),
        "runtime_device_id": "RESEARCH",
        "operation": "reset",
    }

    async def unresolved(*_args: object) -> str | None:
        raise ThreadMembershipLookupError

    monkeypatch.setattr(harness.ingress.deps.resolver, "coalescing_thread_id", unresolved)

    await harness.ingress.handle_text_event(_room_with_members(config, "general", "research"), event)

    assert len(harness.gateway.sent) == 1


@pytest.mark.parametrize(
    ("body", "mentioned", "is_command"),
    [
        ("@Research Expert !help", ["research"], True),
        ("@Research Expert @General /help", ["research", "general"], True),
        ("@mindroom_general !help", ["general"], True),
        # A leading name is stripped only for an agent or team the message's pills mention.
        ("@bob !help", ["@bob:localhost"], False),
        ("@Research Expert !help", [], False),
        ("@Research Expert hello !help", ["research"], False),
    ],
)
def test_leading_mention_pills_of_agents_aim_a_command(
    tmp_path: Path,
    body: str,
    mentioned: list[str],
    is_command: bool,
) -> None:
    """A command behind the mention pills of agents is a command, also when a display name has several words."""
    agents = {"general": AgentConfig(display_name="General"), "research": AgentConfig(display_name="Research Expert")}
    config = bind_runtime_paths(Config(agents=agents), test_runtime_paths(tmp_path))
    harness = _build_harness(config, tmp_path)
    user_ids = [name if name.startswith("@") else _entity_user_id(config, name) for name in mentioned]
    event = _text_event(body)
    event.source["content"]["m.mentions"] = {"user_ids": user_ids}

    facts = harness.dispatcher.deps.ingress.classify(event, room_id=_ROOM_ID)

    assert (command_for(facts, body) is not None) is is_command


@pytest.mark.asyncio
async def test_owner_device_runs_the_selection_chat_sends_in_an_agents_thread(config: Config, tmp_path: Path) -> None:
    """Chat sends `!model` into the thread, naming the device and mentioning nobody: that device still runs it."""
    history = thread_history_result(
        [
            make_visible_message(sender=_SENDER, body="please help", event_id="$thread:localhost"),
            make_visible_message(sender=_entity_user_id(config, "general"), body="sure", event_id="$a:localhost"),
        ],
        is_full_history=True,
    )
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME, thread_history=history)
    event = _text_event("!model reset", thread_id="$thread:localhost")
    event.source["content"]["io.mindroom.model_selection"] = {
        "version": 1,
        "runtime_user_id": _entity_user_id(config, ROUTER_AGENT_NAME),
        "operation": "reset",
    }
    with patch.object(harness.dispatcher.deps.command_executor, "execute", new=AsyncMock()) as execute:
        await harness.ingress.handle_text_event(_room_with_members(config, "general", ROUTER_AGENT_NAME), event)

    execute.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("owner_joined", [True, False])
@pytest.mark.parametrize("body", ["hello there", "!help", "1"])
@pytest.mark.parametrize("pill", ["m.mentions", "html", "non-waking"])
async def test_a_message_aimed_only_at_the_owner_gets_silence(
    tmp_path: Path,
    *,
    owner_joined: bool,
    body: str,
    pill: str,
) -> None:
    """A pill of the owner account targets no agent: the only agent neither answers, runs the command nor picks."""
    agents = {"general": AgentConfig(display_name="General")}
    config = bind_runtime_paths(Config(agents=agents), test_runtime_paths(tmp_path))
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", *([ROUTER_AGENT_NAME] if owner_joined else []))
    room.members_synced = True
    owner_id = _entity_user_id(config, ROUTER_AGENT_NAME)
    event = _text_event(body)
    if pill == "html":
        link = f'<a href="https://matrix.to/#/{owner_id}">MindRoom</a>'
        event.source["content"] |= {"format": "org.matrix.custom.html", "formatted_body": f"{link} {body}"}
    else:
        event.source["content"]["m.mentions"] = {"user_ids": [owner_id]}
        if pill == "non-waking":
            event.source["content"][WAKE_MENTIONED_KEY] = False
    claim = harness.ingress.deps.interactive_questions.claim_interactive_text = AsyncMock(return_value=None)

    with patch.object(harness.dispatcher.deps.command_executor, "execute", new=AsyncMock()) as execute:
        await harness.deliver(room, event)

    execute.assert_not_awaited()
    claim.assert_not_awaited()
    assert harness.runner.requests == []
    assert harness.gateway.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["general", "research"])
async def test_two_bots_with_split_room_snapshots_answer_a_command_once(
    config: Config,
    tmp_path: Path,
    journal_store: EventJournalStore,
    first: str,
) -> None:
    """Two bots that see different members while a join syncs share one saved owner, so one of them answers."""
    seen = {"general": ("general", "research"), "research": ("research",)}
    sent = 0
    for agent_name in sorted(seen, key=lambda name: name != first):
        harness = _build_harness(config, tmp_path / agent_name, agent_name=agent_name)
        harness.runtime.orchestrator.journal_store = journal_store
        await harness.ingress.handle_text_event(_room_with_members(config, *seen[agent_name]), _text_event("!help"))
        sent += len(harness.gateway.sent)

    assert sent == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("first", ["general", "research"])
@pytest.mark.parametrize("managed_speaker", [False, True], ids=["human", "managed-speaker"])
async def test_not_ready_notice_and_the_running_bot_give_a_command_one_outcome(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    journal_store: EventJournalStore,
    first: str,
    *,
    managed_speaker: bool,
) -> None:
    """Only the saved owner acts, with the same requester even when it cannot place the thread."""
    access = ResponderAccessConfig(users=[_SENDER], current_room_members=False)
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General", access=access),
                "research": AgentConfig(display_name="Research", access=access),
                "speaker": AgentConfig(display_name="Speaker", access=ResponderAccessConfig(users=[_OWNER])),
            },
            router=RouterConfig(access=access),
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    thread = "$thread:localhost"
    history = thread_history_result(
        [
            make_visible_message(sender=_SENDER, body="please help", event_id=thread),
            make_visible_message(sender=_entity_user_id(config, "research"), body="sure", event_id="$a:localhost"),
        ],
        is_full_history=True,
    )
    event = _text_event(
        "!help",
        thread_id=thread,
        sender=_entity_user_id(config, "speaker") if managed_speaker else _SENDER,
    )
    if managed_speaker:
        event.source["content"][constants.ACTING_REQUESTER_KEY] = _SENDER
        event.source["content"]["m.mentions"] = {
            "user_ids": [_entity_user_id(config, name) for name in ("general", "research")],
        }

    outcomes: list[tuple[str, str]] = []
    for agent_name in sorted(("general", "research"), key=lambda name: name != first):
        # The running bot's sync has not seen general join, so each bot would elect itself without the saved claim.
        peers = ("general", "research") if agent_name == "general" or not managed_speaker else ("research",)
        room = _joined_room(config, *peers, "speaker", requester=_SENDER)
        harness = _build_harness(config, tmp_path / agent_name, agent_name=agent_name, thread_history=history)
        assert isinstance(harness.runtime.orchestrator, ReadyRuntime)
        harness.runtime.orchestrator.journal_store = journal_store
        if agent_name == "general":

            async def unresolved(*_args: object) -> str | None:
                raise ThreadMembershipLookupError

            monkeypatch.setattr(harness.ingress.deps.resolver, "coalescing_thread_id", unresolved)
        await harness.deliver(room, event)
        await harness.deliver(room, event)
        outcomes.extend((agent_name, send.response_text) for send in harness.gateway.sent)
        if agent_name == first:
            record = await harness.turn_store.get_turn_record(event.event_id)
            assert record is not None
            assert record.requester_id == _SENDER

    [(owner, text)] = outcomes
    assert owner == first
    assert ("could not run that command" in text) == (first == "general")
    suffix = " untargeted" if first == "general" and not managed_speaker else ""
    assert (
        await journal_store.room_event_owner(room.room_id, event.event_id, "command")
        == _entity_user_id(config, first) + suffix
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["general", "research"])
async def test_a_model_selection_gets_no_notice_from_a_bot_its_device_does_not_name(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    journal_store: EventJournalStore,
    first: str,
) -> None:
    """A selection names one device: that bot runs it, and a bot that cannot place its thread stays silent."""
    room = _room_with_members(config, "general", "research")
    event = _text_event("!model reset", thread_id="$thread:localhost")
    event.source["content"]["io.mindroom.model_selection"] = {
        "version": 1,
        "runtime_user_id": _entity_user_id(config, "research"),
        "runtime_device_id": "RESEARCH",
        "operation": "reset",
    }
    outcomes = []
    for agent_name in sorted(("general", "research"), key=lambda name: name != first):
        harness = _build_harness(config, tmp_path / agent_name, agent_name=agent_name)
        harness.runtime.orchestrator.journal_store = journal_store
        harness.runtime.client.device_id = agent_name.upper()
        if agent_name == "general":

            async def unresolved(*_args: object) -> str | None:
                raise ThreadMembershipLookupError

            monkeypatch.setattr(harness.ingress.deps.resolver, "coalescing_thread_id", unresolved)
        with patch.object(harness.dispatcher.deps.command_executor, "execute", new=AsyncMock()) as execute:
            await harness.ingress.handle_text_event(room, event)
        outcomes += [agent_name] * (len(harness.gateway.sent) + execute.await_count)

    assert outcomes == ["research"]


@pytest.mark.asyncio
@pytest.mark.parametrize("denied_at", ["message_received", "plan"])
async def test_a_turn_whose_requester_lost_access_in_the_queue_settles_its_sources_inside_the_fence(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    denied_at: str,
) -> None:
    """A queued turn refused at gate exit, before its hooks or before its plan, settles every source it held."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    gate = harness.runtime.response_admission_gate
    event = _text_event("answer me", event_id="$queued:localhost")
    claim = await harness.turn_store.claim(TurnRecord.create([event.event_id], completed=False))
    assert isinstance(claim, TurnClaim)
    # The message:received hook decides first, then the plan.
    decisions = iter([] if denied_at == "message_received" else [True])
    monkeypatch.setattr(
        harness.policy,
        "can_reply_to_sender_in_room",
        lambda *_args, **_kwargs: next(decisions, False),
    )
    settled: list[tuple[tuple[str, ...], int]] = []

    async def settle(event_ids: tuple[str, ...]) -> None:
        settled.append((event_ids, gate.in_flight_response_count))

    ingress = harness.dispatcher.deps.ingress
    _replace_harness_deps(harness, ingress=IngressValidator(replace(ingress.deps, settle_ignored_sources=settle)))

    await harness.dispatcher.handle_prepared_turn(make_test_turn(room, event, _SENDER, claim=claim))

    assert settled == [((event.event_id,), 1)]
    assert harness.policy.plan_turn_calls == 0
    assert harness.runner.requests == []
    assert not harness.turn_store.has_live_turn_claim(event.event_id)


def _approval_reply(event_id: str = "$approval-reply:localhost") -> nio.RoomMessageText:
    """Return a person's reply to an approval card."""
    return nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "no, use the other file",
                "msgtype": "m.text",
                "m.relates_to": {"m.in_reply_to": {"event_id": "$approval-card:localhost"}},
            },
            "event_id": event_id,
            "sender": _SENDER,
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("already_claimed", [False, True])
async def test_an_approval_reply_claims_its_consumer_before_its_effect_and_answers_no_turn(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    already_claimed: bool,
) -> None:
    """A reply an approval card consumes claims that consumer durably first, and its card is its answer.

    A replay whose consumer is already claimed runs the approval path without claiming again, and never becomes a turn,
    even when the approval it answered is gone.
    """
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _approval_reply()
    steps: list[str] = []

    async def claim(consumer: SemanticConsumer) -> bool:
        steps.append(f"claim:{consumer.value}")
        return True

    async def maybe_approval(*, before_consume: Callable[[], Awaitable[None]] | None, **_kwargs: object) -> bool:
        if already_claimed:
            assert before_consume is None
            return False
        assert before_consume is not None
        await before_consume()
        steps.append("deny_approval")
        return True

    _replace_harness_deps(
        harness,
        semantic_consumer=lambda: SemanticConsumer.APPROVAL_REPLY if already_claimed else None,
        claim_semantic_consumer=claim,
    )
    monkeypatch.setattr("mindroom.turns.ingress.maybe_handle_tool_approval_reply", maybe_approval)

    outcome = await harness.ingress.handle_text_event(room, event)
    await harness.gate.drain_all()

    assert outcome is TurnDispatchOutcome.INTENTIONALLY_IGNORED
    assert steps == ([] if already_claimed else [f"claim:{SemanticConsumer.APPROVAL_REPLY.value}", "deny_approval"])
    assert harness.gate_batches == []
    assert harness.runner.requests == []
    # Its card answers it, so a message that waited for the approval is not skipped as older than it.
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("active_card", [False, True])
async def test_a_reply_that_is_no_approval_answer_is_classified_once_and_dispatched(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    active_card: bool,
) -> None:
    """A text event's provenance is classified once for onboarding, approval, and its turn.

    A reply to an approval card this process holds keeps the lane slot it took before the approval lookup.
    """
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _approval_reply()
    event.source["content"][constants.SUBMISSION_CONTENT_KEY] = {"id": "reply-submission"}
    classified: list[str] = []
    onboarding_requesters: list[str] = []
    reservations: list[tuple[str, str | None]] = []
    classify_event = IngressValidator.classify

    def classify(validator: IngressValidator, inbound: nio.RoomMessageText, **kwargs: str | None) -> IngressFacts:
        classified.append(inbound.event_id)
        return classify_event(validator, inbound, **kwargs)

    async def onboarding(_room: nio.MatrixRoom, _event: nio.RoomMessageFormatted, requester_user_id: str) -> bool:
        onboarding_requesters.append(requester_user_id)
        return False

    reserve = harness.ingress.reserve_prompt_ingress_order

    def record_reservation(room: nio.MatrixRoom, requester_user_id: str, **kwargs: object) -> IngressTicket:
        ticket = reserve(room, requester_user_id, **kwargs)
        reservations.append((requester_user_id, ticket.slot.submission_id))
        return ticket

    monkeypatch.setattr(IngressValidator, "classify", classify)
    _replace_harness_deps(harness, personal_room_command=onboarding)
    monkeypatch.setattr(harness.ingress, "reserve_prompt_ingress_order", record_reservation)
    monkeypatch.setattr("mindroom.turns.ingress.is_process_active_approval_card", lambda _event_id: active_card)
    monkeypatch.setattr("mindroom.turns.ingress.maybe_handle_tool_approval_reply", AsyncMock(return_value=False))

    await harness.deliver(room, event)

    assert classified == [event.event_id]
    assert onboarding_requesters == [_SENDER]
    assert reservations == [(_SENDER, "reply-submission")]
    assert [batch.handled_turn.source_event_ids for batch in harness.gate_batches] == [(event.event_id,)]


@pytest.mark.asyncio
async def test_a_personal_room_command_is_handled_before_any_approval_lookup(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An onboarding command ends its callback before the approval path or a turn sees it."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _approval_reply()
    approval = AsyncMock(return_value=True)

    async def onboarding(*_args: object) -> bool:
        return True

    _replace_harness_deps(harness, personal_room_command=onboarding)
    monkeypatch.setattr("mindroom.turns.ingress.maybe_handle_tool_approval_reply", approval)

    outcome = await harness.ingress.handle_text_event(room, event)

    assert outcome is TurnDispatchOutcome.INTENTIONALLY_IGNORED
    approval.assert_not_awaited()
    assert not await harness.turn_store.is_handled(_ROOM_ID, event.event_id)


@pytest.mark.asyncio
async def test_contended_claim_does_not_strand_the_winner_in_the_senders_lane(
    config: Config,
    tmp_path: Path,
) -> None:
    """A losing duplicate callback must not hold the lane its winner's flush waits on.

    Duplicate delivery runs two callbacks for one event concurrently. The loser
    waits for the winner's turn to settle; the winner's coalesced batch cannot
    flush until every undelivered slot in that sender's lane settles. A loser
    that keeps its slot across the wait closes the cycle: the batch is admitted
    to the gate and never dispatched, with no error logged anywhere.
    """
    # A media event waits out the debounce in the gate, holding its claim, until the drain flushes it, which builds
    # the cycle: ordinary text skips the wait and would be dispatched before the duplicate arrived.
    harness = _build_harness(config, tmp_path, debounce_seconds=60.0)
    room = _room_with_members(config, "general")
    event = _image_event(event_id="$duplicate-delivery:localhost")

    async with asyncio.timeout(10):
        outcomes = [
            await harness.ingress.handle_media_event(room, event),
            await harness.ingress.handle_media_event(room, event),
        ]
        await harness.gate.drain_all()
        await harness.runner.settle_inbox_responses()

    assert outcomes == [TurnDispatchOutcome.DEFERRED, TurnDispatchOutcome.DEFERRED]
    # Two admitted copies would coalesce into one batch, so the batch must hold one media event.
    assert [len(batch.media_events) for batch in harness.gate_batches] == [1]
    assert len(harness.runner.requests) == 1
    assert harness.gate.lanes.all_settled()
    # The duplicate goes back to the journal once the winner's claim is released.
    assert harness.retried_dispatch_sources == [(event.event_id,)]


@pytest.mark.asyncio
async def test_router_relay_ignored_by_this_agent_compacts_exact_callback(
    config: Config,
    tmp_path: Path,
) -> None:
    """A relay routed elsewhere settles locally without indexing a fake response turn."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research", ROUTER_AGENT_NAME)
    relay = _router_relay_event(
        config,
        event_id="$relay-research:localhost",
        original_event_id="$human-research:localhost",
        body=f"{_entity_user_id(config, 'research')} investigate",
        origin_server_ts=1_000_000,
    )

    await harness.deliver(room, relay)

    assert harness.runner.requests == []
    assert await harness.turn_store.get_turn_record("$relay-research:localhost") is None
    assert await harness.turn_store.get_turn_record("$human-research:localhost") is None
    assert harness.ignored_dispatch_sources == [("$relay-research:localhost",)]


@pytest.mark.asyncio
async def test_failed_gate_admission_releases_ingress_claim_once(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rejected gate admission closes the claim it moved into the pending event."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("admission closes")
    claims: list[TurnClaim] = []
    real_claim = harness.turn_store.claim

    async def record_claim(record: TurnRecord) -> TurnClaim | ClaimRefused | ClaimContended:
        result = await real_claim(record)
        if isinstance(result, TurnClaim):
            claims.append(result)
        return result

    monkeypatch.setattr(harness.turn_store, "claim", record_claim)
    monkeypatch.setattr(
        harness.gate,
        "submit_lane_slot",
        MagicMock(side_effect=_IngressAdmissionClosedError),
    )

    obligation_runner = _obligation_runner(
        harness,
        tracking_path=tmp_path / "dispatch-tracking",
        matrix_user_id=_entity_user_id(config, "general"),
        entity_name="general",
        room=room,
    )
    await admit_dispatch_event(obligation_runner, room, event, EventKind.MESSAGE, EventClass.ACTIONABLE)

    with pytest.raises(_IngressAdmissionClosedError):
        await obligation_runner.callbacks.on_message(room, event)

    assert len(claims) == 1
    assert await obligation_runner.store.is_pending(event.event_id)
    assert not harness.turn_store.has_live_turn_claim(event.event_id)
    competing_claim = await real_claim(TurnRecord.create([event.event_id], completed=False))
    assert isinstance(competing_claim, TurnClaim)
    competing_claim.release()


@pytest.mark.asyncio
async def test_failed_media_admission_remains_a_pending_exact_callback(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A closed media lane must raise through the durable boundary for recovery."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _image_event(event_id="$media-admission-closed:localhost")
    monkeypatch.setattr(
        harness.gate,
        "submit_lane_slot",
        MagicMock(side_effect=_IngressAdmissionClosedError),
    )
    obligation_runner = _obligation_runner(
        harness,
        tracking_path=tmp_path / "dispatch-tracking",
        matrix_user_id=_entity_user_id(config, "general"),
        entity_name="general",
        room=room,
    )
    await admit_dispatch_event(obligation_runner, room, event, EventKind.MEDIA, EventClass.ACTIONABLE)

    with pytest.raises(_IngressAdmissionClosedError):
        await obligation_runner.callbacks.on_message(room, event)

    assert await obligation_runner.store.is_pending(event.event_id)


@pytest.mark.asyncio
async def test_router_silent_ignore_compacts_exact_callback(config: Config, tmp_path: Path) -> None:
    """A router ignore without a visible voice echo explicitly settles its source."""
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general")
    event = _text_event("hello there", event_id="$router-ignore:localhost")

    obligation_runner = _obligation_runner(
        harness,
        tracking_path=tmp_path / "dispatch-tracking",
        matrix_user_id=_entity_user_id(config, ROUTER_AGENT_NAME),
        entity_name=ROUTER_AGENT_NAME,
        room=room,
    )
    _replace_harness_deps(
        harness,
        visible_responses=VisibleResponseReconciler(
            replace(
                harness.dispatcher.deps.visible_responses.deps,
                settle_ignored_sources=obligation_runner.settle_intentionally_ignored_turn_sources,
            ),
        ),
    )

    await admit_dispatch_event(obligation_runner, room, event, EventKind.MESSAGE, EventClass.ACTIONABLE)
    await obligation_runner.drain_once()
    await harness.gate.drain_all()

    assert harness.policy.plan_turn_calls == 1
    assert harness.runner.requests == []
    assert await harness.turn_store.get_turn_record(event.event_id) is None
    assert not await obligation_runner.store.is_pending(event.event_id)


@pytest.mark.asyncio
async def test_unmentioned_managed_attachment_settles_before_unavailable_thread_history(
    config: Config,
    tmp_path: Path,
) -> None:
    """Non-actionable managed chatter must not become a poison retry during hydration."""
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general")
    event = _managed_file_event(
        config,
        event_id="$managed-attachment:localhost",
        thread_id="$unavailable-root:localhost",
    )
    reader = harness.ingress.deps.resolver.deps.conversation_reader
    history_error = RuntimeError("RoomEventRelationsError: M_NOT_FOUND: Event not found in room")
    reader.read.side_effect = history_error
    reader.read_strict.side_effect = history_error
    received_event_ids: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED)
    async def received(context: MessageReceivedContext) -> None:
        received_event_ids.append(context.envelope.source_event_id)

    plugin = SimpleNamespace(
        name="managed-ingress-observer",
        discovered_hooks=(received,),
        discovered_automations=(),
        entry_config=PluginEntryConfig(path="./plugins/managed-ingress-observer"),
        plugin_order=0,
    )
    hook_context = harness.dispatcher.deps.ingress_hook_runner.hook_context
    hook_context.hook_registry_state.registry = HookRegistry.from_plugins([cast("Any", plugin)])

    outcome = await harness.ingress.handle_media_event(room, event)
    await harness.gate.drain_all()

    assert outcome is TurnDispatchOutcome.DEFERRED
    assert harness.ignored_dispatch_sources == [(event.event_id,)]
    assert harness.retried_dispatch_sources == []
    assert received_event_ids == [event.event_id]
    reader.read.assert_not_awaited()
    reader.read_strict.assert_not_awaited()
    assert harness.policy.plan_turn_calls == 0
    assert harness.runner.requests == []


@pytest.mark.asyncio
async def test_managed_follow_up_cannot_settle_human_source_queued_before_it(
    config: Config,
    tmp_path: Path,
) -> None:
    """Mixed-requester backlogs dispatch per requester, so managed chatter settles only itself."""
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general")
    human_event = _text_event(
        "please inspect the attachment",
        event_id="$human-follow-up:localhost",
        thread_id="$unavailable-root:localhost",
        origin_server_ts=999,
    )
    managed_event = _managed_file_event(
        config,
        event_id="$managed-follow-up:localhost",
        thread_id="$unavailable-root:localhost",
    )
    pending_events = (
        make_pending_event(
            human_event,
            room,
            source_kind=MESSAGE_SOURCE_KIND,
            requester_user_id=_SENDER,
            active_follow_up=True,
        ),
        make_pending_event(
            managed_event,
            room,
            source_kind=MEDIA_SOURCE_KIND,
            active_follow_up=True,
            facts=harness.ingress.deps.ingress.classify(
                managed_event,
                source_kind=MEDIA_SOURCE_KIND,
                room_id=room.room_id,
            ),
        ),
    )
    reader = harness.ingress.deps.resolver.deps.conversation_reader
    history_error = RuntimeError("RoomEventRelationsError: M_NOT_FOUND: Event not found in room")
    reader.read.side_effect = history_error
    reader.read_strict.side_effect = history_error
    key = active_follow_up_coalescing_key(room.room_id, "$unavailable-root:localhost")
    retried_batches: list[tuple[str, ...]] = []

    def record_failed_batch(_room_id: str, source_event_ids: tuple[str, ...]) -> None:
        retried_batches.append(source_event_ids)

    gate = CoalescingGate(
        dispatch_turn=harness.dispatcher.handle_prepared_turn,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
        on_dispatch_failure=record_failed_batch,
    )

    for pending_event in pending_events:
        await gate.admit(
            key,
            ready_result=ReadyPendingEvent(pending_event=pending_event),
            source_event_id=pending_event.event.event_id,
        )
    await gate.drain_all()

    assert harness.ignored_dispatch_sources == [(managed_event.event_id,)]
    assert retried_batches == [(human_event.event_id,)]
    assert reader.read.await_count + reader.read_strict.await_count > 0
    assert harness.policy.plan_turn_calls == 0
    assert harness.runner.requests == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_sender_outside_reply_allowlist_is_dropped_at_precheck(tmp_path: Path) -> None:
    """An unauthorized sender is filtered at precheck and the turn gets a terminal record."""
    config = bind_runtime_paths(
        with_responder_access(
            Config(agents={"general": AgentConfig(display_name="General")}),
            "general",
            users=["@owner:localhost"],
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("hello from a stranger")

    await harness.deliver(room, event)

    assert harness.policy.plan_turn_calls == 0
    assert harness.runner.requests == []
    assert harness.gateway.sent == []
    # The drop is terminal: the turn is recorded so restarts never resurrect it.
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id) is True


@pytest.mark.asyncio
async def test_policy_ignore_sends_nothing_and_compacts_callback(config: Config, tmp_path: Path) -> None:
    """An ignore plan compacts exact callback truth without recording a turn."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")
    event = _text_event("untagged message with multiple visible responders")

    await harness.deliver(room, event)

    assert harness.policy.plan_turn_calls == 1
    assert harness.runner.requests == []
    assert harness.gateway.sent == []
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id) is False
    assert harness.ignored_dispatch_sources == [(event.event_id,)]


@pytest.mark.asyncio
async def test_policy_respond_crosses_seam_as_immutable_values(config: Config, tmp_path: Path) -> None:
    """A respond plan invokes the runner once with value-only ResponseRequest inputs.

    Pins the one-way ingress→execution seam: the request carries an immutable
    ``ResponsePayloadPreparation`` value (no callbacks back into turn dispatch),
    and the recorded outcome lands in the durable turn store.
    """
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("please summarize the build failure")

    await harness.deliver(room, event)

    # Conversational turns flow through the coalescing gate, unlike commands.
    assert len(harness.gate_batches) == 1
    assert harness.policy.plan_turn_calls == 1
    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]

    assert request.prompt == "please summarize the build failure"
    assert request.user_id == _SENDER
    assert request.correlation_id == event.event_id
    assert request.current_timestamp_ms == float(event.server_timestamp)
    assert request.current_prompt_is_structured is False
    # Display names ride along as an ingress snapshot of the synced room cache.
    general_user_id = _entity_user_id(config, "general")
    assert request.member_display_names == {_SENDER: _SENDER, general_user_id: general_user_id}
    assert request.response_envelope.requester_id == _SENDER
    assert request.response_envelope.target.room_id == _ROOM_ID
    assert request.sources == ResponseSources(
        pending_event_ids=(event.event_id,),
        logical_source_event_ids=(event.event_id,),
    )
    # A rootable room-level message becomes its own thread root.
    assert request.response_envelope.target.resolved_thread_id == event.event_id

    preparation = request.payload_preparation
    assert isinstance(preparation, ResponsePayloadPreparation)
    assert preparation.prompt == "please summarize the build failure"
    assert preparation.action_kind == "individual"
    assert preparation.target_member_names is None
    assert preparation.payload_inputs == DispatchPayloadInputs(
        message_attachment_ids=(),
        trusted_attachment_ids=(),
        media_events=(),
    )
    # The envelope crosses the seam as the same value the dispatch was planned with.
    assert request.response_envelope is preparation.dispatch.envelope

    # Payload data crosses the seam as values, not closures: the request has no
    # prepare-after-lock callback and nothing callable rides inside the
    # preparation value. The request does carry the inbox handoff signal, which
    # the runner fires once it reserves the room-scope root's thread lock.
    request_field_names = {request_field.name for request_field in fields(ResponseRequest)}
    assert "prepare_after_lock" not in request_field_names
    assert request.on_lifecycle_reserved is not None
    assert request.on_lifecycle_lock_acquired is None
    assert not any(callable(getattr(preparation, preparation_field.name)) for preparation_field in fields(preparation))

    metadata = request.matrix_run_metadata
    assert metadata is not None
    assert metadata[run_metadata_keys.MATRIX_SOURCE_EVENT_IDS_METADATA_KEY] == [event.event_id]
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id) is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("held", "mention"),
    [(False, None), (True, None), (True, "general"), (True, "research"), (True, "person")],
)
async def test_a_message_waiting_for_a_pending_approval_gets_an_hourglass(
    config: Config,
    tmp_path: Path,
    held: bool,
    mention: str | None,
) -> None:
    """A human message to a conversation an approval holds is marked as waiting, unless it is for another agent.

    The queue records whether it is for another participant, so it never shares a turn with messages for this agent.
    """
    harness = _build_harness(config, tmp_path)
    harness.runner.lifecycle_coordinator.held_for_approval = held
    room = _room_with_members(config, "general", "research")
    event = _text_event("and what about tomorrow?")
    if mention is not None:
        mentioned = "@someone:localhost" if mention == "person" else _entity_user_id(config, mention)
        event.source["content"]["m.mentions"] = {"user_ids": [mentioned]}

    await harness.ingress.handle_text_event(room, event)
    await wait_for_background_tasks(timeout=SETTLE_TIMEOUT_SECONDS, owner=harness.ingress.deps.runtime)

    waits = held and mention in {None, "general"}
    assert harness.gateway.reactions == ([(event.event_id, "⏳", "approval_wait")] if waits else [])
    # A message for another participant never asks to be told to this agent's running reply.
    assert harness.runner.lifecycle_coordinator.notice_requests == (
        [event.event_id] if mention in {None, "general"} else []
    )
    await harness.gate.drain_all()
    assert [batch.event.for_another_participant for batch in harness.gate_batches] == [
        {None: None, "general": False}.get(mention, True),
    ]


def test_a_message_no_human_sent_never_looks_up_the_approvals_holding_its_conversation() -> None:
    """Only a human's message can wait for an approval, so the reaction asks who sent it before it scans the holds."""
    envelope = request_envelope(source_kind=SCHEDULED_SOURCE_KIND)
    conversations = MagicMock()
    support = SimpleNamespace(response_runner=SimpleNamespace(lifecycle_coordinator=conversations))

    mark_waiting_for_approval(support, envelope.target, envelope)

    conversations.approval_holds.assert_not_called()


@pytest.mark.asyncio
async def test_bridge_alias_crosses_execution_seam_as_one_canonical_requester(tmp_path: Path) -> None:
    """Requester-owned execution must not split one human across configured bridge identities."""
    canonical_sender = "@owner:localhost"
    bridge_sender = "@bridge_owner:localhost"
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General",
                    access=ResponderAccessConfig(users=[canonical_sender]),
                ),
            },
            authorization={"aliases": {canonical_sender: [bridge_sender]}},
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    room.add_member(bridge_sender, bridge_sender, None)
    event = _text_event("use my private state", sender=bridge_sender)

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.user_id == canonical_sender
    assert request.response_envelope.requester_id == canonical_sender
    assert request.response_envelope.origin.transport_sender_id == bridge_sender


@pytest.mark.asyncio
async def test_trusted_router_relay_preserves_transport_sender_while_canonicalizing_requester(tmp_path: Path) -> None:
    """A trusted relay keeps its bot provenance while the human owns execution."""
    canonical_sender = "@owner:localhost"
    bridge_sender = "@bridge_owner:localhost"
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General",
                    access=ResponderAccessConfig(users=[canonical_sender]),
                ),
            },
            authorization={"aliases": {canonical_sender: [bridge_sender]}},
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    router_sender = _entity_user_id(config, ROUTER_AGENT_NAME)
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "@general use my private state",
                "msgtype": "m.text",
                constants.ORIGINAL_SENDER_KEY: bridge_sender,
                constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            },
            "event_id": "$router-relay:localhost",
            "sender": router_sender,
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.user_id == canonical_sender
    assert request.response_envelope.requester_id == canonical_sender
    assert request.response_envelope.origin.transport_sender_id == router_sender


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("admitted", [False, True])
async def test_router_handoff_runs_as_the_bot_account_it_routes(tmp_path: Path, *, admitted: bool) -> None:
    """A routed bot-account message runs as that bot account, so access applies to it rather than to the router."""
    bot_account = "@telegram:localhost"
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General",
                    access=ResponderAccessConfig(users=[bot_account if admitted else "@owner:localhost"]),
                ),
            },
            bot_accounts=[bot_account],
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    router_sender = _entity_user_id(config, ROUTER_AGENT_NAME)
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "@general could you help with this?",
                "msgtype": "m.text",
                "m.mentions": {"user_ids": [_entity_user_id(config, "general")]},
                constants.ORIGINAL_SENDER_KEY: bot_account,
                constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            },
            "event_id": "$router-bot-relay:localhost",
            "sender": router_sender,
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert [request.user_id for request in harness.runner.requests] == ([bot_account] if admitted else [])
    assert [request.response_envelope.requester_id for request in harness.runner.requests] == (
        [bot_account] if admitted else []
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_router_voice_echo_for_a_bot_account_is_display_only(tmp_path: Path) -> None:
    """The router's visible transcript of bot-account audio starts no turn, just like a human's."""
    bot_account = "@telegram:localhost"
    config = bind_runtime_paths(
        Config(
            agents={"general": AgentConfig(display_name="General", access=ResponderAccessConfig(users=[bot_account]))},
            bot_accounts=[bot_account],
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "🎤 @general could you help with this?",
                "msgtype": "m.text",
                "m.mentions": {"user_ids": [_entity_user_id(config, "general")]},
                constants.ORIGINAL_SENDER_KEY: bot_account,
                constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                constants.VISIBLE_ROUTER_VOICE_ECHO_KEY: True,
            },
            "event_id": "$router-bot-voice-echo:localhost",
            "sender": _entity_user_id(config, ROUTER_AGENT_NAME),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert harness.runner.requests == []


def _voice_echo_event(config: Config, sender_name: str) -> nio.RoomMessageText:
    """Return the visible transcript one managed account posted of a person's voice message that names General."""
    return nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "🎤 @general could you help with this?",
                "msgtype": "m.text",
                "m.mentions": {"user_ids": [_entity_user_id(config, "general")]},
                constants.ORIGINAL_SENDER_KEY: _SENDER,
                constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                constants.VISIBLE_ROUTER_VOICE_ECHO_KEY: True,
            },
            "event_id": "$voice-echo:localhost",
            "sender": _entity_user_id(config, sender_name),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )


@pytest.mark.asyncio
async def test_old_router_echo_is_not_a_turn(config: Config, tmp_path: Path) -> None:
    """A transcript the router posted before agents posted their own stays display-only."""
    harness = _build_harness(config, tmp_path)

    await harness.deliver(
        _room_with_members(config, "general", ROUTER_AGENT_NAME),
        _voice_echo_event(config, ROUTER_AGENT_NAME),
    )

    assert harness.runner.requests == []


@pytest.mark.asyncio
async def test_agent_echo_is_not_a_turn_for_other_bots(config: Config, tmp_path: Path) -> None:
    """The transcript an answering agent posts is display-only for every other bot, whomever it names."""
    harness = _build_harness(config, tmp_path)

    await harness.deliver(_room_with_members(config, "general", "research"), _voice_echo_event(config, "research"))

    assert harness.runner.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("spoken", ["who can review the new PR?", "a long recording " * 3_500], ids=["short", "long"])
async def test_voice_message_is_routed_on_its_transcript(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spoken: str,
) -> None:
    """A steward selects a voice message's responder from its transcript and posts nothing itself.

    Its route carries the transcript as its prompt, and again for the responder to post unless it is a long one.
    """
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    event = _thread_upload_event("m.audio", event_id="$voice:localhost", origin_server_ts=1_000_000)
    content = {
        **event.source["content"],
        "msgtype": "m.text",
        "body": spoken,
        constants.SOURCE_KIND_KEY: VOICE_SOURCE_KIND,
        constants.ORIGINAL_SENDER_KEY: _SENDER,
        constants.VOICE_TRANSCRIPT_KEY: True,
    }
    transcript = PreparedIngress(
        sender=_SENDER,
        event_id=event.event_id,
        body=content["body"],
        source={**event.source, "content": content},
        payload_trusted=True,
    )
    monkeypatch.setattr(
        InboundTurnNormalizer,
        "prepare_voice_event",
        AsyncMock(return_value=_VoiceNormalizationResult(event=transcript)),
    )
    select = AsyncMock(return_value=ResponderSelection("general"))
    monkeypatch.setattr("mindroom.router.relay.suggest_responder_for_message", select)

    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    await harness.ingress.handle_media_event(room, event)
    await harness.gate.drain_all()

    assert select.await_args.args[0] == spoken
    [route] = harness.gateway.routes
    carried = {event.event_id: spoken} if len(spoken) < content_keys.ROUTE_VOICE_TRANSCRIPTS_LIMIT else None
    assert route.get(content_keys.ROUTE_VOICE_TRANSCRIPTS_KEY) == carried
    assert route["body"] == spoken
    assert harness.gateway.sent == []


@pytest.fixture
def voice_config(tmp_path: Path) -> Config:
    """Block speech independently from the permitted chat destination."""
    return bind_runtime_paths(
        Config.model_validate(
            {
                "agents": {"general": {"display_name": "General"}, "research": {"display_name": "Research"}},
                "voice": {"enabled": True},
                "ai_policy": {"default": ["local"], "purposes": {"chat": "any"}},
            },
        ),
        test_runtime_paths(tmp_path),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("room_zone", [False, True], ids=["global-policy", "room-zone"])
async def test_voice_policy_notice_retries_without_dispatching_audio(
    voice_config: Config,
    tmp_path: Path,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
    room_zone: bool,
) -> None:
    """A blocked event retries two failed notice sends, then settles without a turn or audio fallback."""
    if room_zone:
        voice_config.ai_policy = None
        voice_config.agents["general"].allow_ai_tags = ["local"]
    harness = _build_harness(voice_config, tmp_path)
    room = _room_with_members(voice_config, "general")
    bot_id = _entity_user_id(voice_config, "general")
    event = mentioned_voice_event(room, mention=bot_id)
    send = AsyncMock(side_effect=[None, RuntimeError("Matrix reply lost"), "$notice:localhost"])
    download = AsyncMock(return_value=Audio(content=b"audio", mime_type="audio/ogg"))
    retry = Mock()
    settle = AsyncMock()
    monkeypatch.setattr(harness.gateway, "send_text", send)
    monkeypatch.setattr(harness.gate, "_on_undelivered_source", retry)
    monkeypatch.setattr(harness.gate, "_on_intentionally_ignored_sources", settle)
    harness.runtime.orchestrator.journal_store = harness.journal_store
    monkeypatch.setattr(voice_handler, "_download_audio", download)

    for attempt in range(3):
        assert await harness.ingress.handle_media_event(room, event) is TurnDispatchOutcome.DEFERRED
        await harness.gate.drain_all()
        assert retry.call_count == min(attempt + 1, 2)
        assert settle.await_count == (attempt == 2)

    settle.assert_awaited_once_with((event.event_id,))
    assert await harness.journal_store.room_event_owner(room.room_id, event.event_id, "voice_policy_blocked") == bot_id
    assert send.await_count == 3
    first, *repeats = [call.args[0] for call in send.await_args_list]
    assert first.transaction_id
    assert all(request.transaction_id == first.transaction_id for request in repeats)
    assert first.response_text == "Audio wasn't processed because voice.stt is blocked by AI policy (speech)."
    assert first.extra_content == {"msgtype": "m.notice"}
    download.assert_not_awaited()
    assert not harness.gate_batches
    assert await harness.turn_store.prepared_voice_for_source(event.event_id) is None
    assert forbid_outbound_network == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("raw_fallback", [False, True], ids=["normalize", "raw-fallback"])
async def test_room_voice_policy_blocks_before_download_or_attachment_registration(
    voice_config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_fallback: bool,
) -> None:
    """The room's zone gates both inbound preparation paths before they handle the audio bytes."""
    voice_config.ai_policy = None
    voice_config.agents["general"].allow_ai_tags = ["local"]
    with_responder_access(voice_config, "general", users=[_SENDER])
    harness = _build_harness(voice_config, tmp_path)
    room = _room_with_members(voice_config, "general")
    event = mentioned_voice_event(room, mention=_entity_user_id(voice_config, "general"))
    download = AsyncMock(return_value=Audio(content=b"audio", mime_type="audio/ogg"))
    register = AsyncMock(return_value=None)
    monkeypatch.setattr(voice_handler, "_download_audio", download)
    monkeypatch.setattr(voice_handler, "register_audio_attachment", register)
    normalizer = harness.voice.deps.readiness.normalizer
    prepare = normalizer.prepare_raw_voice_fallback_event if raw_fallback else normalizer.prepare_voice_event

    with pytest.raises(AIPolicyError, match=r"voice\.stt"):
        await prepare(VoiceNormalizationRequest(room=room, event=event, thread_id=None))

    download.assert_not_awaited()
    register.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_voice_checkpoint_rechecks_room_zone_on_restart(voice_config: Config, tmp_path: Path) -> None:
    """An enabled STT destination allowed when checkpointed can be blocked on replay."""
    voice_config.ai_policy = None
    with_responder_access(voice_config, "general", users=[_SENDER])
    harness = _build_harness(voice_config, tmp_path)
    room = _room_with_members(voice_config, "general")
    event = mentioned_voice_event(room, mention=_entity_user_id(voice_config, "general"))
    checkpoint = PreparedVoiceSource.from_content(
        "A saved transcript",
        {"msgtype": "m.text", "body": "A saved transcript", constants.VOICE_TRANSCRIPT_KEY: True},
    )
    assert await harness.turn_store.record_prepared_voice(room.room_id, event.event_id, checkpoint) == checkpoint
    args = {
        "room": room,
        "event": event,
        "target": MessageTarget.resolve(room.room_id, None, event.event_id),
        "coalescing_thread_id": None,
        "dispatch_timing": None,
    }
    assert (await harness.voice.deps.readiness.prepare(**args)).body == checkpoint.body

    voice_config.agents["general"].allow_ai_tags = ["local"]
    restarted = _build_harness(voice_config, tmp_path)
    assert await restarted.turn_store.prepared_voice_for_source(event.event_id) == checkpoint
    with pytest.raises(AIPolicyError, match=r"voice\.stt"):
        await restarted.voice.deps.readiness.prepare(**args)


@pytest.fixture
def contact_voice(tmp_path: Path) -> tuple[Config, nio.MatrixRoom, nio.RoomMessageAudio]:
    """A human contact can address an owner-only personal agent only in its contact room."""
    paths = test_runtime_paths(tmp_path)
    owner, contact = "@owner:localhost", "@contact:example.com"
    roster = PersonalAgentRoster(
        entries=[
            PersonalAgentRosterEntry(
                template="mind",
                user_id=owner,
                username="owner",
                agent_name="mind_owner",
                matrix_username=None,
                user_display_name="Owner",
                source_room_id="!lobby:localhost",
            ),
        ],
    )
    roster_path = personal_agent_roster_path(paths)
    roster_path.parent.mkdir(parents=True, exist_ok=True)
    roster_path.write_text(roster.model_dump_json(), encoding="utf-8")
    config = bind_runtime_paths(
        Config.model_validate(
            {
                "personal_agents": {
                    "mind": {"agent": {"display_name": "Mind", "contacts": {}, "allow_ai_tags": ["local"]}},
                },
                "voice": {"enabled": True, "stt": {"api_key": "test-speech-key"}},
            },
        ),
        paths,
    )
    room = _room_with_members(config, ROUTER_AGENT_NAME, "mind_owner", room_id="!contact:localhost")
    room.add_member(contact, None, None)
    record = ContactRecord(
        id="c1",
        status="active",
        requester=ContactParty(kind="agent", id="mind_owner", owner=owner),
        target=ContactParty(kind="person", id=contact, owner=contact),
        reason="Plan dinner",
        requester_side=ContactSide(),
        target_side=ContactSide(),
        origin_room_id="!origin:localhost",
        origin_thread_id=None,
        room_id=room.room_id,
    )
    update_contacts(paths, lambda book: book.contacts.append(record))
    return config, room, mentioned_voice_event(room, sender=contact, mention=_entity_user_id(config, "mind_owner"))


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("path", ["prepare", "raw-fallback", "checkpoint-replay"])
async def test_contact_voice_blocks_cloud_stt_before_download(
    contact_voice: tuple[Config, nio.MatrixRoom, nio.RoomMessageAudio],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    """Honor the joined personal agent's zone even when the contact has no direct access grant."""
    config, room, event = contact_voice
    readiness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME).voice.deps.readiness
    download = AsyncMock(return_value=None)
    monkeypatch.setattr(voice_handler, "_download_audio", download)
    request = VoiceNormalizationRequest(room=room, event=event, thread_id=None)
    operation: Awaitable[object]
    if path == "checkpoint-replay":
        checkpoint = PreparedVoiceSource.from_content(
            "A saved transcript",
            {"msgtype": "m.text", "body": "A saved transcript", constants.VOICE_TRANSCRIPT_KEY: True},
        )
        assert await readiness.turn_store.record_prepared_voice(room.room_id, event.event_id, checkpoint) == checkpoint
        operation = readiness.prepare(
            room=room,
            event=event,
            target=MessageTarget.resolve(room.room_id, None, event.event_id),
            coalescing_thread_id=None,
            dispatch_timing=None,
        )
    elif path == "raw-fallback":
        operation = readiness.normalizer.prepare_raw_voice_fallback_event(request)
    else:
        operation = readiness.normalizer.prepare_voice_event(request)

    with pytest.raises(AIPolicyError, match=r"voice\.stt"):
        await operation

    download.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_contact_voice_keeps_local_stt_transcript_when_cloud_normalization_is_blocked(
    contact_voice: tuple[Config, nio.MatrixRoom, nio.RoomMessageAudio],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A contact's audio can reach local STT, but its text cannot reach the cloud normalizer."""
    config, room, event = contact_voice
    config.voice.stt = VoiceSTTConfig(provider="openai_compatible", host="http://localhost:10301", tags=["local"])
    readiness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME).voice.deps.readiness
    monkeypatch.setattr(
        voice_handler,
        "_download_audio",
        AsyncMock(return_value=Audio(content=b"audio", mime_type="audio/ogg")),
    )
    normalizer = ScriptedModel([answer("Normalized transcript.")])
    requests: list[httpx.Request] = []

    def transcribe(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"text": "raw transcript"})

    stt_client = partial(httpx.AsyncClient, transport=httpx.MockTransport(transcribe))
    with (
        patch.object(httpx, "AsyncClient", side_effect=stt_client),
        patch("mindroom.providers.registry._build_adapter", return_value=normalizer),
    ):
        prepared = await readiness.normalizer.prepare_voice_event(
            VoiceNormalizationRequest(room=room, event=event, thread_id=None),
        )

    assert [str(request.url) for request in requests] == ["http://localhost:10301/v1/audio/transcriptions"]
    assert normalizer.requests == []
    assert prepared is not None
    assert prepared.event.body == f"{constants.VOICE_PREFIX}raw transcript"


@pytest.mark.asyncio
async def test_voice_disabled_dispatches_real_raw_audio_and_replays_its_checkpoint(
    voice_config: Config,
    tmp_path: Path,
    forbid_outbound_network: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The chat path gets audio with no STT notice when voice transcription is disabled."""
    voice_config.voice.enabled = False
    harness = _build_harness(voice_config, tmp_path)
    harness.runner.answers = False  # Keep the checkpoint until the simulated replay.
    room = _room_with_members(voice_config, "general")
    event = mentioned_voice_event(room, mention=_entity_user_id(voice_config, "general"))
    download = AsyncMock(return_value=Audio(content=b"audio", mime_type="audio/ogg"))
    monkeypatch.setattr(voice_handler, "_download_audio", download)

    await harness.ingress.handle_media_event(room, event)
    await harness.gate.drain_all()

    [batch] = harness.gate_batches
    prepared = batch.event
    assert prepared.source["content"][constants.VOICE_RAW_AUDIO_FALLBACK_KEY] is True
    [request] = harness.runner.requests
    assert request.payload_preparation is not None
    inputs = request.payload_preparation.payload_inputs
    assert inputs.raw_audio_fallback
    assert request.eligible_prompts == ()
    assert inputs.trusted_attachment_ids == tuple(prepared.source["content"][constants.ATTACHMENT_IDS_KEY])
    assert harness.gateway.sent == []
    checkpoint = await harness.turn_store.prepared_voice_for_source(event.event_id)
    assert checkpoint is not None
    args = {
        "room": room,
        "event": event,
        "target": MessageTarget.resolve(room.room_id, checkpoint.coalescing_thread_id, event.event_id).with_thread_root(
            checkpoint.thread_id,
        ),
        "coalescing_thread_id": checkpoint.coalescing_thread_id,
        "dispatch_timing": None,
    }
    assert (await harness.voice.deps.readiness.prepare(**args)).source["content"] == prepared.source["content"]
    voice_config.voice.enabled = True
    with pytest.raises(AIPolicyError, match=r"voice\.stt"):
        await harness.voice.deps.readiness.prepare(**args)
    download.assert_awaited_once()
    assert forbid_outbound_network == []


@pytest.mark.asyncio
async def test_voice_policy_notice_skips_unaddressed_ingress(
    voice_config: Config,
    tmp_path: Path,
) -> None:
    """An agent that was not addressed does not announce an STT refusal."""
    harness = _build_harness(voice_config, tmp_path)
    room = _room_with_members(voice_config, "general", "research")
    elsewhere = mentioned_voice_event(room, mention=_entity_user_id(voice_config, "research"))
    assert await harness.ingress.handle_media_event(room, elsewhere) is TurnDispatchOutcome.DEFERRED
    await harness.gate.drain_all()
    assert harness.gateway.sent == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("sender_name", [ROUTER_AGENT_NAME, "research"])
@pytest.mark.parametrize("skip_mentions", [True, False])
async def test_moved_thread_copy_that_names_an_agent_starts_no_turn(
    config: Config,
    tmp_path: Path,
    sender_name: str,
    skip_mentions: bool,
) -> None:
    """A copied message that names an agent wakes it unless the copy carries the mention guard."""
    with_responder_access(config, "general", users=[_entity_user_id(config, sender_name)])
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research", ROUTER_AGENT_NAME)
    event = _text_event(
        "@general could you help with this?",
        event_id="$moved-copy:localhost",
        thread_id=_THREAD_ROOT,
        sender=_entity_user_id(config, sender_name),
    )
    content = event.source["content"]
    content["m.mentions"] = {}
    if skip_mentions:
        content[constants.SKIP_MENTIONS_KEY] = True
    if sender_name == ROUTER_AGENT_NAME:
        content[constants.ORIGINAL_SENDER_KEY] = _SENDER

    await harness.deliver(room, event)

    # Without the guard the agent wakes, and the relay sender, never the original human, is the requester.
    expected_requesters = [] if skip_mentions else [_entity_user_id(config, sender_name)]
    assert [request.user_id for request in harness.runner.requests] == expected_requesters


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_a_file_that_ignores_mentions_keeps_the_mention_in_text_batched_with_it(
    config: Config,
    tmp_path: Path,
) -> None:
    """An agent's file and its recipient text share one batch, and the file's flag must not erase the text's mention."""
    with_responder_access(config, "general", users=[_entity_user_id(config, "research")])
    harness = _build_harness(config, tmp_path, debounce_seconds=1.0)
    room = _room_with_members(config, "general", "research")
    file_event = _managed_file_event(
        config,
        event_id="$research-file:localhost",
        thread_id=_THREAD_ROOT,
        sender_name="research",
    )
    file_event.source["content"][constants.SKIP_MENTIONS_KEY] = True
    text_event = _text_event(
        "@general please review the attached report",
        event_id="$research-text:localhost",
        thread_id=_THREAD_ROOT,
        origin_server_ts=1_001,
        sender=_entity_user_id(config, "research"),
    )
    text_event.source["content"]["m.mentions"] = {"user_ids": [_entity_user_id(config, "general")]}

    await harness.ingress.handle_media_event(room, file_event)
    await harness.deliver(room, text_event)

    assert [turn.handled_turn.source_event_ids for turn in harness.gate_batches] == [
        (file_event.event_id, text_event.event_id),
    ]
    assert len(harness.runner.requests) == 1


_OWNER = "@owner:localhost"


def _owner_only_general_config(tmp_path: Path) -> Config:
    """Return general reachable only by the owner, and research reachable by anyone in the room."""
    return bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General", access=ResponderAccessConfig(users=[_OWNER])),
                "research": AgentConfig(display_name="Research"),
            },
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )


def _entity_reply_event(
    config: Config,
    *,
    sender: str,
    acting_requester: str,
    mention: str | None = "general",
    event_id: str = "$agent-reply:localhost",
) -> nio.RoomMessageText:
    """Return one reply that research (or ``sender``) wrote for a human requester."""
    content: dict[str, Any] = {
        "body": "@general please take this over" if mention else "Here is my answer",
        "msgtype": "m.text",
        constants.ACTING_REQUESTER_KEY: acting_requester,
    }
    if mention is not None:
        content["m.mentions"] = {"user_ids": [_entity_user_id(config, mention)]}
    return nio.RoomMessageText.from_dict(
        {
            "content": content,
            "event_id": event_id,
            "sender": sender,
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )


def _joined_room(config: Config, *entity_names: str, requester: str = _OWNER) -> nio.MatrixRoom:
    """Return a room with complete membership in which the requester an agent reply acts for is joined."""
    room = _room_with_members(config, *entity_names)
    room.add_member(requester, requester, None)
    room.members_synced = True
    return room


def _final_reply_edit(
    config: Config,
    *,
    placeholder_id: str,
    event_id: str,
    status: str = content_keys.STREAM_STATUS_COMPLETED,
    body: str = "@general please take this over",
) -> nio.RoomMessageText:
    """Return research's edit that delivers its reply for the owner into its placeholder, as delivery builds it."""
    content = build_edit_event_content(
        event_id=placeholder_id,
        new_content={
            "body": body,
            "msgtype": "m.text",
            "m.mentions": {"user_ids": [_entity_user_id(config, "general")]},
        },
        new_text=body,
        extra_content={constants.ACTING_REQUESTER_KEY: _OWNER, content_keys.STREAM_STATUS_KEY: status},
    )
    return _final_reply_edit_event(config, content, event_id=event_id)


def _final_reply_edit_event(config: Config, content: dict[str, Any], *, event_id: str) -> nio.RoomMessageText:
    """Return research's edit event carrying this content."""
    return nio.RoomMessageText.from_dict(
        {
            "content": content,
            "event_id": event_id,
            "sender": _entity_user_id(config, "research"),
            "origin_server_ts": 1_000_001,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )


def _admit_placeholder(harness: _Harness, placeholder_id: str, thread_id: str | None = _THREAD_ROOT) -> None:
    """Record the placeholder as admitted into this thread, or at room level."""
    resolver = harness.ingress.deps.resolver
    resolver.deps = replace(resolver.deps, relations=make_relation_lookup(threads={placeholder_id: thread_id}))


class _NoEditRegeneration:
    """Edit regenerator that records the edits it receives and regenerates nothing."""

    def __init__(self) -> None:
        self.edit_event_ids: list[str] = []
        self.edit_facts: list[IngressFacts] = []

    async def handle_message_edit(
        self,
        room: nio.MatrixRoom,  # noqa: ARG002
        event: nio.RoomMessageText,
        event_info: EventInfo,  # noqa: ARG002
        facts: IngressFacts,
    ) -> None:
        self.edit_event_ids.append(event.event_id)
        self.edit_facts.append(facts)


def _split_reply_events(
    config: Config,
    *,
    placeholder_id: str,
    thread_id: str | None,
    delivery_id: str,
    event_prefix: str,
) -> list[nio.RoomMessageText]:
    """Return research's long reply for the owner as delivery splits it: its final edit, then its continuations."""
    sections = "\n\n".join(f"## Part {index}\n\nDetail {index} of the plan." for index in range(2500))
    body = f"@general please take this over.\n\n{sections}\n\nEND-MARKER"
    identity = {"principal": _entity_user_id(config, "research"), "delivery_id": delivery_id, "stage": "final"}
    content = build_edit_event_content(
        event_id=placeholder_id,
        new_content={
            "body": body,
            "msgtype": "m.text",
            "m.mentions": {"user_ids": [_entity_user_id(config, "general")]},
            DURABLE_DELIVERY_ID_KEY: identity,
        },
        new_text=body,
        extra_content={
            constants.ACTING_REQUESTER_KEY: _OWNER,
            content_keys.STREAM_STATUS_KEY: content_keys.STREAM_STATUS_COMPLETED,
            DURABLE_DELIVERY_ID_KEY: identity,
        },
    )
    segmented = segment_matrix_content(
        content,
        room_encrypted=False,
        continuation_thread_id=thread_id,
        continuation_reply_to_event_id=placeholder_id,
    )
    assert segmented is not None
    assert len(segmented.continuations) >= 2
    return [
        _final_reply_edit_event(config, part, event_id=f"${event_prefix}-{index}:localhost")
        for index, part in enumerate((segmented.first, *segmented.continuations))
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("placeholder_thread", [_THREAD_ROOT, None])
async def test_an_agents_split_reply_wakes_the_mentioned_agent_once_with_all_of_it(
    tmp_path: Path,
    placeholder_thread: str | None,
) -> None:
    """A reply delivered in several messages answers as one turn on all of them, and its regeneration wakes no one.

    At room level a thread-mode agent still reads every segment, which then has no thread relation.
    """
    config = _owner_only_general_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _joined_room(config, "general", "research")
    research = _entity_user_id(config, "research")
    placeholder_id = "$placeholder:localhost"
    _admit_placeholder(harness, placeholder_id, placeholder_thread)
    placeholder = _entity_reply_event(config, sender=research, acting_requester=_OWNER, event_id=placeholder_id)
    placeholder.source["content"]["body"] = "Thinking..."
    placeholder.source["content"][content_keys.STREAM_STATUS_KEY] = content_keys.STREAM_STATUS_PENDING
    if placeholder_thread is not None:
        placeholder.source["content"]["m.relates_to"] = {"rel_type": "m.thread", "event_id": placeholder_thread}
    await harness.deliver(room, placeholder)

    segments = _split_reply_events(
        config,
        placeholder_id=placeholder_id,
        thread_id=placeholder_thread,
        delivery_id="turn-1",
        event_prefix="split",
    )
    for segment in segments:
        await harness.ingress.handle_text_event(room, segment)
    await harness.gate.drain_all()
    await harness.runner.settle_inbox_responses()

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.sources.logical_source_event_ids == tuple(segment.event_id for segment in segments)
    assert request.reply_to_event_id == placeholder_id
    assert request.response_envelope.target.resolved_thread_id == (placeholder_thread or placeholder_id)
    assert "please take this over" in request.prompt
    assert "END-MARKER" in request.prompt

    regenerated = _split_reply_events(
        config,
        placeholder_id=placeholder_id,
        thread_id=placeholder_thread,
        delivery_id="turn-2",
        event_prefix="regenerated",
    )
    for segment in regenerated:
        await harness.ingress.handle_text_event(room, segment)
    await harness.gate.drain_all()
    await harness.runner.settle_inbox_responses()
    assert len(harness.runner.requests) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_mentioned_agent_acts_for_the_human_an_agent_reply_was_written_for(tmp_path: Path) -> None:
    """The mentioned agent authorizes and runs as the human, while the replying agent stays the author."""
    config = _owner_only_general_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _joined_room(config, "general", "research")
    research = _entity_user_id(config, "research")

    await harness.deliver(room, _entity_reply_event(config, sender=research, acting_requester=_OWNER))

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.user_id == _OWNER
    assert request.response_envelope.requester_id == _OWNER
    assert request.response_envelope.origin.transport_sender_id == research
    assert request.response_envelope.origin.acting_sender_id == research


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_mentioned_agent_ignores_an_agent_reply_for_a_human_its_access_excludes(tmp_path: Path) -> None:
    """A human the mentioned agent would refuse directly cannot reach it through another agent's reply."""
    config = _owner_only_general_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")
    event = _entity_reply_event(config, sender=_entity_user_id(config, "research"), acting_requester=_SENDER)

    await harness.deliver(room, event)

    assert harness.policy.plan_turn_calls == 0
    assert harness.runner.requests == []
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id) is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("admitted", [False, True])
async def test_mentioned_agent_acts_for_the_bot_account_an_agent_reply_was_written_for(
    tmp_path: Path,
    *,
    admitted: bool,
) -> None:
    """A configured bot account is held to the mentioned agent's access like a human, not run as the replying agent."""
    bot_account = "@telegram:localhost"
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General",
                    access=ResponderAccessConfig(users=[bot_account if admitted else _OWNER]),
                ),
                "research": AgentConfig(display_name="Research"),
            },
            bot_accounts=[bot_account],
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path)
    room = _joined_room(config, "general", "research", requester=bot_account)
    event = _entity_reply_event(config, sender=_entity_user_id(config, "research"), acting_requester=bot_account)

    await harness.deliver(room, event)

    assert [request.user_id for request in harness.runner.requests] == ([bot_account] if admitted else [])


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_acting_requester_written_by_a_human_is_ignored(tmp_path: Path) -> None:
    """Only a managed entity's own reply may name the requester it acts for."""
    config = _owner_only_general_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")

    await harness.deliver(room, _entity_reply_event(config, sender=_SENDER, acting_requester=_OWNER))

    assert harness.policy.plan_turn_calls == 0
    assert harness.runner.requests == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_unmentioned_agent_reply_for_a_human_stays_agent_chatter(tmp_path: Path) -> None:
    """Naming a human requester does not turn another agent's unaddressed reply into a human message."""
    config = _owner_only_general_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")
    event = _entity_reply_event(
        config,
        sender=_entity_user_id(config, "research"),
        acting_requester=_OWNER,
        mention=None,
    )

    await harness.deliver(room, event)

    assert harness.policy.plan_turn_calls == 0
    assert harness.runner.requests == []
    assert harness.ignored_dispatch_sources == [(event.event_id,)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_agent_still_drops_its_own_reply_that_names_a_human_requester(tmp_path: Path) -> None:
    """An agent's echo of its own reply is dropped, whoever the reply was written for."""
    config = _owner_only_general_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")
    event = _entity_reply_event(config, sender=_entity_user_id(config, "general"), acting_requester=_OWNER)

    await harness.deliver(room, event)

    assert harness.policy.plan_turn_calls == 0
    assert harness.runner.requests == []
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id) is False


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("membership", ["joined", "invited", "departed", "unknown"])
async def test_agent_reply_wakes_a_mentioned_agent_only_while_its_requester_is_joined(
    tmp_path: Path,
    membership: str,
) -> None:
    """An agent's mention wakes another agent only while the person it acts for is joined to the room."""
    config = _owner_only_general_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")
    room.add_member(_OWNER, _OWNER, None, invited=membership == "invited")
    if membership == "departed":
        room.remove_member(_OWNER)
    room.members_synced = membership != "unknown"
    harness.ingress._client().joined_members.return_value = nio.JoinedMembersError("unavailable")
    event = _entity_reply_event(config, sender=_entity_user_id(config, "research"), acting_requester=_OWNER)

    await harness.deliver(room, event)

    assert [request.user_id for request in harness.runner.requests] == ([_OWNER] if membership == "joined" else [])
    if membership != "joined":
        assert harness.ignored_dispatch_sources == [(event.event_id,)]


def test_consecutive_agent_reply_limit_defaults_to_fifty_and_must_be_positive() -> None:
    """The limit on consecutive agent messages is fifty unless configured, and never below one."""
    assert DefaultsConfig().max_consecutive_agent_replies == 50
    with pytest.raises(ValidationError, match="max_consecutive_agent_replies"):
        DefaultsConfig(max_consecutive_agent_replies=0)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_agents_stop_waking_each_other_at_the_limit_until_a_person_writes(tmp_path: Path) -> None:
    """Consecutive agent messages since a person last wrote stop the chain; a new person message restarts it."""
    config = _owner_only_general_config(tmp_path)
    config.defaults.max_consecutive_agent_replies = 2
    harness = _build_harness(config, tmp_path)
    room = _joined_room(config, "general", "research")
    general = _entity_user_id(config, "general")
    research = _entity_user_id(config, "research")
    owner_message = make_visible_message(sender=_OWNER, body="@research look into it", event_id=_THREAD_ROOT)
    general_message = make_visible_message(sender=general, body="@research here is more")

    def reply(event_id: str) -> nio.RoomMessageText:
        event = _entity_reply_event(config, sender=research, acting_requester=_OWNER, event_id=event_id)
        event.source["content"]["m.relates_to"] = {"rel_type": "m.thread", "event_id": _THREAD_ROOT}
        return event

    capped = reply("$capped-reply:localhost")
    _serve_conversation(
        harness,
        [owner_message, general_message, make_visible_message(sender=research, event_id=capped.event_id)],
    )
    await harness.deliver(room, capped)

    assert harness.runner.requests == []
    assert harness.ignored_dispatch_sources == [(capped.event_id,)]

    resumed = reply("$resumed-reply:localhost")
    _serve_conversation(
        harness,
        [
            owner_message,
            general_message,
            make_visible_message(sender=research, event_id=capped.event_id),
            make_visible_message(sender=_OWNER, body="keep going"),
            make_visible_message(sender=research, event_id=resumed.event_id),
        ],
    )
    await harness.deliver(room, resumed)

    assert [request.response_envelope.source_event_id for request in harness.runner.requests] == [resumed.event_id]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("placeholder_thread", [_THREAD_ROOT, None])
async def test_mention_in_an_agents_finished_reply_wakes_the_mentioned_agent_once(
    tmp_path: Path,
    placeholder_thread: str | None,
) -> None:
    """A reply delivered as the final edit of its placeholder dispatches its mention once, answering that reply."""
    config = _owner_only_general_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _joined_room(config, "general", "research")
    research = _entity_user_id(config, "research")
    placeholder_id = "$placeholder:localhost"
    _admit_placeholder(harness, placeholder_id, placeholder_thread)
    placeholder = _entity_reply_event(config, sender=research, acting_requester=_OWNER, event_id=placeholder_id)
    placeholder.source["content"]["body"] = "Thinking..."
    placeholder.source["content"][content_keys.STREAM_STATUS_KEY] = content_keys.STREAM_STATUS_PENDING
    if placeholder_thread is not None:
        placeholder.source["content"]["m.relates_to"] = {"rel_type": "m.thread", "event_id": placeholder_thread}
    final_edit = _final_reply_edit(config, placeholder_id=placeholder_id, event_id="$final:localhost")

    await harness.deliver(room, placeholder)
    assert harness.runner.requests == []
    await harness.deliver(room, final_edit)
    await harness.deliver(room, final_edit)
    await harness.deliver(
        room,
        _final_reply_edit(config, placeholder_id=placeholder_id, event_id="$regenerated:localhost"),
    )

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.user_id == _OWNER
    assert request.response_envelope.origin.acting_sender_id == research
    # The answer replies to the finished reply, in its thread, or in a new thread on it.
    assert request.reply_to_event_id == placeholder_id
    assert request.response_envelope.target.resolved_thread_id == (placeholder_thread or placeholder_id)
    assert request.sources.logical_source_event_ids == (final_edit.event_id,)
    assert request.sources.discovery_event_ids == (placeholder_id,)
    assert "please take this over" in request.prompt


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_placeholder_the_mentioned_agent_cannot_answer_does_not_swallow_the_finished_reply(
    tmp_path: Path,
) -> None:
    """A placeholder carries no requester, so its refusal must not mark the turn its finished reply needs."""
    config = _owner_only_general_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _joined_room(config, "general", "research")
    placeholder_id = "$placeholder:localhost"
    _admit_placeholder(harness, placeholder_id)
    placeholder = _entity_reply_event(
        config,
        sender=_entity_user_id(config, "research"),
        acting_requester=_OWNER,
        mention=None,
        event_id=placeholder_id,
    )
    content = placeholder.source["content"]
    del content[constants.ACTING_REQUESTER_KEY]
    content["body"] = "Thinking..."
    content[content_keys.STREAM_STATUS_KEY] = content_keys.STREAM_STATUS_PENDING
    content["m.relates_to"] = {"rel_type": "m.thread", "event_id": _THREAD_ROOT}

    await harness.deliver(room, placeholder)
    await harness.deliver(room, _final_reply_edit(config, placeholder_id=placeholder_id, event_id="$final:localhost"))

    assert len(harness.runner.requests) == 1
    assert harness.runner.requests[0].user_id == _OWNER


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("status", [content_keys.STREAM_STATUS_CANCELLED, content_keys.STREAM_STATUS_ERROR])
async def test_cancelled_or_failed_agent_reply_never_wakes_the_agent_it_mentions(tmp_path: Path, status: str) -> None:
    """Only a completed reply hands off; a stopped or failed one stays an agent's edit, which changes nothing."""
    config = _owner_only_general_config(tmp_path)
    # The edit path checks the editing agent's own account, so general admits research here.
    with_responder_access(config, "general", users=[_OWNER, _entity_user_id(config, "research")])
    harness = _build_harness(config, tmp_path)
    regenerator = _NoEditRegeneration()
    _replace_harness_deps(harness, edit_regenerator=regenerator)
    room = _joined_room(config, "general", "research")
    _admit_placeholder(harness, "$placeholder:localhost")
    edit = _final_reply_edit(
        config,
        placeholder_id="$placeholder:localhost",
        event_id="$stopped:localhost",
        status=status,
    )

    await harness.deliver(room, edit)

    assert harness.runner.requests == []
    assert regenerator.edit_event_ids == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_agent_reply_finished_through_a_sidecar_still_acts_for_its_requester(tmp_path: Path) -> None:
    """An oversized final reply keeps its requester inside the replacement content, where the handoff reads it."""
    config = _owner_only_general_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _joined_room(config, "general", "research")
    placeholder_id = "$placeholder:localhost"
    _admit_placeholder(harness, placeholder_id)
    uploads: list[bytes] = []

    async def upload(**kwargs: Any) -> tuple[nio.UploadResponse, None]:  # noqa: ANN401
        uploads.append(kwargs["data_provider"](None, None).read())
        return nio.UploadResponse("mxc://localhost/final-reply"), None

    upload_client = make_matrix_client_mock()
    upload_client.upload = AsyncMock(side_effect=upload)
    body = "@general please take this over. " + "Details. " * 4_000
    edit = _final_reply_edit(config, placeholder_id=placeholder_id, event_id="$final:localhost", body=body)
    sidecar_content = await prepare_large_message(upload_client, _ROOM_ID, edit.source["content"], room_encrypted=False)
    assert sidecar_content[constants.ACTING_REQUESTER_KEY] == _OWNER
    harness.ingress._client().download = AsyncMock(
        return_value=MagicMock(spec=nio.DownloadResponse, body=uploads[0]),
    )

    await harness.deliver(room, _final_reply_edit_event(config, sidecar_content, event_id="$final:localhost"))

    assert [request.user_id for request in harness.runner.requests] == [_OWNER]
    assert harness.runner.requests[0].prompt.count("Details.") == 4_000


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_command_an_agent_wrote_for_a_human_runs_with_that_humans_authority(tmp_path: Path) -> None:
    """A human cannot change entities their access excludes by having another agent post the command."""
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General", access=ResponderAccessConfig(users=[_OWNER])),
                "research": AgentConfig(display_name="Research", access=ResponderAccessConfig(users=[_SENDER])),
            },
            models={"default": ModelConfig(provider="openai", id="test-model")},
            router={"access": {"current_room_members": False, "members_of_rooms": [], "users": [_SENDER]}},
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path, agent_name="research")
    room = _joined_room(config, ROUTER_AGENT_NAME, "general", "research", requester=_SENDER)
    thread_root = "$thread-root:localhost"
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "!model default",
                "msgtype": "m.text",
                "m.mentions": {"user_ids": [_entity_user_id(config, "research")]},
                "m.relates_to": {"rel_type": "m.thread", "event_id": thread_root},
                constants.ACTING_REQUESTER_KEY: _SENDER,
            },
            "event_id": "$agent-command:localhost",
            "sender": _entity_user_id(config, "general"),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id) is True
    overrides = resolve_thread_model_override(runtime_paths_for(config), thread_root, config=config)
    assert set(overrides.active) == {"research", ROUTER_AGENT_NAME}


@pytest.mark.asyncio
async def test_desktop_command_an_agent_wrote_for_a_human_is_refused(tmp_path: Path) -> None:
    """Only the human may change their Desktop target; an agent posting the command for them is refused."""
    config = bind_runtime_paths(
        Config(
            agents={
                "code": AgentConfig(display_name="Code", tools=["desktop"]),
                "general": AgentConfig(display_name="General"),
            },
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path, agent_name="code")
    shared_room, room = _room_with_members(config, "code", "general"), _room_with_members(config, "code")
    shared_room.members_synced = room.members_synced = True
    credentials = get_runtime_credentials_manager(runtime_paths_for(config))
    seed_desktop_document(
        credentials,
        {"device_user_id": _SENDER, "device_id": "DEVICE", "device_ed25519": "desktop-key"},
        requester_id=_SENDER,
        agent_name="code",
    )

    def disconnect_event(sender: str, event_id: str, *, named: bool = False) -> nio.RoomMessageText:
        return nio.RoomMessageText.from_dict(
            {
                "content": {
                    "body": "!desktop disconnect code confirm" if named else "!desktop disconnect confirm",
                    "msgtype": "m.text",
                    "m.mentions": {"user_ids": [_entity_user_id(config, "code")]},
                    constants.ACTING_REQUESTER_KEY: _SENDER,
                },
                "event_id": event_id,
                "sender": sender,
                "origin_server_ts": 1_000_000,
                "room_id": _ROOM_ID,
                "type": "m.room.message",
            },
        )

    await harness.deliver(
        shared_room,
        disconnect_event(_entity_user_id(config, "general"), "$agent-command:localhost", named=True),
    )

    assert harness.gateway.sent[-1].response_text == "❌ Agents cannot run this command for you. Send it yourself."
    assert load_desktop_credentials(credentials, requester_id=_SENDER, agent_name="code") is not None

    await harness.deliver(room, disconnect_event(_SENDER, "$human-command:localhost"))

    assert harness.gateway.sent[-1].response_text.startswith("✅ Desktop disconnected for you and agent `code`: `pair:")
    assert load_desktop_credentials(credentials, requester_id=_SENDER, agent_name="code") == {
        "v": 2,
        "legacy_untargeted_ok": False,
        "devices": [],
    }


@pytest.mark.asyncio
async def test_scheduled_task_text_never_runs_as_a_command(tmp_path: Path) -> None:
    """An agent cannot run a command as the human by scheduling its text in a new thread."""
    config = bind_runtime_paths(
        Config(agents={"code": AgentConfig(display_name="Code", tools=["desktop"])}),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "code")
    room.members_synced = True
    credentials = get_runtime_credentials_manager(runtime_paths_for(config))
    seed_desktop_document(
        credentials,
        {"device_user_id": _SENDER, "device_id": "DEVICE", "device_ed25519": "desktop-key"},
        requester_id=_SENDER,
        agent_name="code",
    )
    workflow = ScheduledWorkflow(
        schedule_type="once",
        message="!desktop disconnect confirm",
        description="Disconnect Desktop",
        created_by=_SENDER,
        room_id=_ROOM_ID,
        new_thread=True,
    )
    content = await _prepare_scheduled_trigger(
        make_matrix_client_mock(),
        workflow,
        config,
        runtime_paths_for(config),
        make_conversation_reader_mock(),
        HookRegistryState(HookRegistry.empty()),
        "task-1",
        None,
        MessageTarget.for_scheduled_task(workflow),
        "correlation-1",
    )
    assert content is not None
    assert content["body"] == "!desktop disconnect confirm"
    event = nio.RoomMessageText.from_dict(
        {
            "content": content,
            "event_id": "$scheduled-command:localhost",
            "sender": _entity_user_id(config, "code"),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert load_desktop_credentials(credentials, requester_id=_SENDER, agent_name="code") is not None
    assert all("Desktop disconnected" not in sent.response_text for sent in harness.gateway.sent)


@pytest.mark.asyncio
async def test_agent_reply_for_a_human_does_not_share_that_humans_follow_up_batch(
    config: Config,
    tmp_path: Path,
) -> None:
    """A backlog splits a human's follow-up from an agent reply written for them, so only the reply is chatter."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")
    thread_root = "$thread-root:localhost"
    human_event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "@general please also check the logs",
                "msgtype": "m.text",
                "m.mentions": {"user_ids": [_entity_user_id(config, "general")]},
                "m.relates_to": {"rel_type": "m.thread", "event_id": thread_root},
            },
            "event_id": "$human-follow-up:localhost",
            "sender": _SENDER,
            "origin_server_ts": 999,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )
    agent_event = _entity_reply_event(
        config,
        sender=_entity_user_id(config, "research"),
        acting_requester=_SENDER,
        mention=None,
        event_id="$agent-follow-up:localhost",
    )
    agent_event.source["content"]["m.relates_to"] = {"rel_type": "m.thread", "event_id": thread_root}
    agent_pending = make_pending_event(
        agent_event,
        room,
        source_kind=MESSAGE_SOURCE_KIND,
        active_follow_up=True,
        payload_trusted=True,
        facts=harness.ingress.deps.ingress.classify(agent_event, room_id=room.room_id),
    )
    assert agent_pending.facts.acts_for_requester
    pending_events = (
        make_pending_event(
            human_event,
            room,
            source_kind=MESSAGE_SOURCE_KIND,
            requester_user_id=_SENDER,
            active_follow_up=True,
        ),
        agent_pending,
    )
    gate = CoalescingGate(
        dispatch_turn=harness.dispatcher.handle_prepared_turn,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
    )

    for pending_event in pending_events:
        await gate.admit(
            active_follow_up_coalescing_key(room.room_id, thread_root),
            ready_result=ReadyPendingEvent(pending_event=pending_event),
            source_event_id=pending_event.event.event_id,
        )
    await gate.drain_all()
    await harness.runner.settle_inbox_responses()

    assert harness.ignored_dispatch_sources == [(agent_event.event_id,)]
    assert [request.sources.logical_source_event_ids for request in harness.runner.requests] == [
        (human_event.event_id,),
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_policy_planning_waits_for_config_replacement_before_authorizing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A turn prechecked before reload must plan against the replacement policy."""
    runtime_paths = test_runtime_paths(tmp_path / "runtime")
    old_config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General",
                    access=ResponderAccessConfig(users=[_SENDER]),
                ),
            },
        ),
        runtime_paths,
    )
    new_config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General",
                    access=ResponderAccessConfig(users=[]),
                ),
            },
        ),
        runtime_paths,
    )
    harness = _build_harness(old_config, tmp_path)
    room = _room_with_members(old_config, "general")
    event = _text_event("please answer after the reload")
    admission_gate = harness.runtime.response_admission_gate
    assert admission_gate.close_if_idle()

    plan_started = asyncio.Event()
    gate_wait_started = _observe_admission_wait(harness, monkeypatch)
    real_plan_turn = harness.policy.plan_turn

    async def observed_plan_turn(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        plan_started.set()
        return await real_plan_turn(*args, **kwargs)

    monkeypatch.setattr(harness.policy, "plan_turn", observed_plan_turn)
    delivery_task = asyncio.create_task(harness.deliver(room, event))
    try:
        await asyncio.wait_for(gate_wait_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        assert not plan_started.is_set()
        harness.runtime.orchestrator.config = new_config
    except BaseException:
        admission_gate.reopen()
        await _cleanup_failed_task(delivery_task)
        raise

    admission_gate.reopen()
    await asyncio.wait_for(delivery_task, timeout=SETTLE_TIMEOUT_SECONDS)
    assert harness.policy.plan_turn_calls == 0
    assert harness.runner.requests == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_ingress_denial_waits_for_config_replacement_before_settling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient pre-publication denial must not terminally discard the turn."""
    runtime_paths = test_runtime_paths(tmp_path / "runtime")
    old_config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General",
                    access=ResponderAccessConfig(users=[]),
                ),
            },
        ),
        runtime_paths,
    )
    new_config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General",
                    access=ResponderAccessConfig(users=[_SENDER]),
                ),
            },
        ),
        runtime_paths,
    )
    harness = _build_harness(old_config, tmp_path)
    room = _room_with_members(old_config, "general")
    event = _text_event("authorize me after the reload")
    admission_gate = harness.runtime.response_admission_gate
    assert admission_gate.close_if_idle()

    gate_wait_started = _observe_admission_wait(harness, monkeypatch)
    delivery_task = asyncio.create_task(harness.deliver(room, event))
    try:
        await asyncio.wait_for(gate_wait_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        assert not delivery_task.done()
        harness.runtime.orchestrator.config = new_config
    except BaseException:
        admission_gate.reopen()
        await _cleanup_failed_task(delivery_task)
        raise

    admission_gate.reopen()
    await asyncio.wait_for(delivery_task, timeout=SETTLE_TIMEOUT_SECONDS)
    assert len(harness.runner.requests) == 1
    assert harness.ignored_dispatch_sources == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_command_waits_for_config_replacement_and_rechecks_authorization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A command prechecked before reload must not execute under a replacement deny policy."""
    runtime_paths = test_runtime_paths(tmp_path / "runtime")
    old_config = bind_runtime_paths(
        Config(
            agents={"general": AgentConfig(display_name="General")},
            router={"access": {"current_room_members": False, "members_of_rooms": [], "users": [_SENDER]}},
        ),
        runtime_paths,
    )
    new_config = bind_runtime_paths(
        Config(
            agents={"general": AgentConfig(display_name="General")},
            router={"access": {"current_room_members": False, "members_of_rooms": [], "users": []}},
        ),
        runtime_paths,
    )
    harness = _build_harness(old_config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(old_config, ROUTER_AGENT_NAME, "general")
    event = _text_event("!help", event_id="$command-during-reload:localhost")
    admission_gate = harness.runtime.response_admission_gate
    assert admission_gate.close_if_idle()

    gate_wait_started = _observe_admission_wait(harness, monkeypatch)
    delivery_task = asyncio.create_task(harness.deliver(room, event))
    try:
        await asyncio.wait_for(gate_wait_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        assert harness.gateway.sent == []
        harness.runtime.orchestrator.config = new_config
    except BaseException:
        admission_gate.reopen()
        await _cleanup_failed_task(delivery_task)
        raise

    admission_gate.reopen()
    await asyncio.wait_for(delivery_task, timeout=SETTLE_TIMEOUT_SECONDS)
    assert harness.gateway.sent == []
    assert harness.ignored_dispatch_sources == []
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("may_answer", [True, False])
async def test_a_steward_runs_no_command_of_a_person_it_only_routes_for(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    may_answer: bool,
) -> None:
    """Permission to route runs no command: a command runs only for a person its owner may answer."""
    harness = _build_harness(config, tmp_path, agent_name="general")
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general")
    event = _text_event("!help", event_id="$routed-only-command:localhost")
    monkeypatch.setattr(harness.policy, "can_reply_to_sender_in_room", lambda *_args, **_kwargs: may_answer)
    monkeypatch.setattr(harness.policy, "routes_for_sender_in_room", lambda *_args, **_kwargs: True)

    await harness.deliver(room, event)

    assert len(harness.gateway.sent) == (1 if may_answer else 0)
    assert harness.ignored_dispatch_sources == ([] if may_answer else [(event.event_id,)])


@pytest.mark.asyncio
@pytest.mark.parametrize("may_answer", [True, False])
async def test_a_steward_runs_none_of_its_hooks_on_a_message_it_only_routes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    may_answer: bool,
) -> None:
    """Permission to route runs no hook: a steward's `message:received` hooks see only people it may answer."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    monkeypatch.setattr(harness.policy, "can_reply_to_sender_in_room", lambda *_args, **_kwargs: may_answer)
    monkeypatch.setattr(harness.policy, "routes_for_sender_in_room", lambda *_args, **_kwargs: True)
    hooks = AsyncMock(return_value=False)
    monkeypatch.setattr(harness.dispatcher.deps.ingress_hook_runner, "emit_message_received_hooks", hooks)
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("general")),
    )

    await harness.deliver(room, _text_event("who can help with this?", event_id="$routed-only:localhost"))

    assert hooks.await_count == (1 if may_answer else 0)
    assert len(harness.gateway.routes) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mentions_owner", [True, False])
async def test_the_owner_runs_room_hooks_and_posts_nothing_where_only_it_listens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mentions_owner: bool,
) -> None:
    """The owner account alone in a room hands a person's message to `message:received` hooks and answers nothing."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME)
    monkeypatch.setattr(harness.policy, "can_reply_to_sender_in_room", lambda *_args, **_kwargs: True)
    hooks = AsyncMock(return_value=False)
    monkeypatch.setattr(harness.dispatcher.deps.ingress_hook_runner, "emit_message_received_hooks", hooks)
    event = _text_event("note this down", event_id="$owner-only:localhost")
    if mentions_owner:
        event.source["content"]["m.mentions"] = {"user_ids": [_entity_user_id(config, ROUTER_AGENT_NAME)]}

    await harness.deliver(room, event)

    assert hooks.await_count == 1
    assert harness.runner.requests == []
    assert harness.gateway.sent == []
    assert harness.gateway.routes == []


@pytest.mark.asyncio
@pytest.mark.parametrize(("members", "routes"), [((), 0), (("general", "research"), 1)], ids=["alone", "steward"])
async def test_owner_ingress_admits_route_work_and_never_a_reply_turn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    members: tuple[str, ...],
    routes: int,
) -> None:
    """The owner account never runs a reply turn: its queued work ends in a route as steward, or in nothing."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, *members)
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("general")),
    )

    await harness.deliver(room, _text_event("who can help with this?", event_id="$unmentioned:localhost"))

    assert harness.runner.requests == []
    assert harness.gateway.sent == []
    assert len(harness.gateway.routes) == routes


@pytest.mark.asyncio
async def test_a_steward_settles_the_message_it_routed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A route ends its steward's work on the message, which it settles instead of leaving it for recovery to find."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("general")),
    )
    event = _text_event("who can help with this?", event_id="$routed:localhost")

    await harness.deliver(room, event)

    assert len(harness.gateway.routes) == 1
    assert harness.ignored_dispatch_sources == [(event.event_id,)]


@pytest.mark.asyncio
async def test_policy_decision_reserves_config_until_response_handoff(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reload cannot commit between reply authorization and runner handoff."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("keep this decision atomic")
    pending_write_started = asyncio.Event()
    continue_pending_write = asyncio.Event()
    real_record_pending_turn = harness.turn_store.record_pending_turn

    async def hold_pending_write(turn_record: TurnRecord) -> turn_rows.PendingTurn | None:
        pending_write_started.set()
        await continue_pending_write.wait()
        return await real_record_pending_turn(turn_record)

    monkeypatch.setattr(harness.turn_store, "record_pending_turn", hold_pending_write)
    admission_gate = harness.runtime.response_admission_gate
    reload_closed_gate = False
    delivery_task = asyncio.create_task(harness.deliver(room, event))
    try:
        await asyncio.wait_for(pending_write_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        reload_closed_gate = admission_gate.close_if_idle()
        assert not reload_closed_gate
    except BaseException:
        if reload_closed_gate:
            admission_gate.reopen()
        continue_pending_write.set()
        await _cleanup_failed_task(delivery_task)
        raise

    continue_pending_write.set()
    await asyncio.wait_for(delivery_task, timeout=SETTLE_TIMEOUT_SECONDS)
    assert len(harness.runner.requests) == 1


@pytest.mark.asyncio
async def test_an_emote_is_answered_like_any_other_user_message(config: Config, tmp_path: Path) -> None:
    """`/me asks the bot to X` produces a reply, with its body as the prompt.

    Driven through the journal dispatcher rather than turn ingress directly,
    because the thing that refused an emote was the journal's kind binding, not
    the turn engine: the event was committed as actionable work and then
    discarded by an ``isinstance`` check before any turn existed.

    An emote is text written in the third person, so the prompt is the body
    verbatim. Nothing downstream is told the message was an emote, which is why
    mentions, routing, and commands need no emote-specific handling.
    """
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _emote_event("asks the bot to summarize the build failure", event_id="$emote:localhost")
    obligation_runner = _obligation_runner(
        harness,
        tracking_path=tmp_path / "dispatch-tracking",
        matrix_user_id=_entity_user_id(config, "general"),
        entity_name="general",
        room=room,
    )

    await admit_dispatch_event(obligation_runner, room, event, EventKind.MESSAGE, EventClass.ACTIONABLE)
    await obligation_runner.drain_once()
    await harness.gate.drain_all()
    await harness.runner.settle_inbox_responses()

    assert harness.policy.plan_turn_calls == 1
    assert len(harness.runner.requests) == 1
    assert harness.runner.requests[0].prompt == "asks the bot to summarize the build failure"
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id) is True


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [[], {}, 1], ids=["list", "dict", "number"])
async def test_a_stream_status_that_is_not_text_does_not_hide_a_message(
    config: Config,
    tmp_path: Path,
    status: object,
) -> None:
    """Any room member can write a status, so one that is not text is not one.

    The message is answered like any other. Raising here instead would leave
    its source pending in the journal, and the room's ordered replay would then
    retry it forever ahead of every later message.
    """
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("Summarize the build failure", event_id="$malformed-status:localhost")
    event.source["content"][content_keys.STREAM_STATUS_KEY] = status

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    assert harness.runner.requests[0].prompt == "Summarize the build failure"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", sorted(content_keys.UNFINISHED_REPLY_STATUSES))
async def test_a_message_still_being_written_is_not_dispatched(
    config: Config,
    tmp_path: Path,
    status: str,
) -> None:
    """An unfinished reply waits for the revision that finishes it."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("Thinking...", event_id="$unfinished:localhost")
    event.source["content"][content_keys.STREAM_STATUS_KEY] = status

    outcome = await harness.ingress.handle_text_event(room, event)

    assert outcome is TurnDispatchOutcome.INTENTIONALLY_IGNORED
    assert harness.policy.plan_turn_calls == 0
    assert harness.runner.requests == []


@pytest.mark.asyncio
async def test_response_waits_for_pending_context_persistence_before_generation(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session-backed generation must not start before its cleanup context is durable.

    Edit and redaction cleanup and a replay after a crash find the generated run through the turn row, so the
    row and its response context have committed by the time the runner starts generating.
    """
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("persist my response context first")
    real_write = TurnRecordStore.write
    pending_write_started = asyncio.Event()
    release_pending_write = asyncio.Event()
    committed_at_generation: list[TurnRecord | None] = []
    generate_response = harness.runner.generate_response

    async def write_with_barrier(
        records: TurnRecordStore,
        operation: object,
        *args: object,
        **kwargs: object,
    ) -> object:
        if _is_pending_write_for(operation, args, event.event_id):
            pending_write_started.set()
            await release_pending_write.wait()
        return await real_write(records, operation, *args, **kwargs)

    async def generate_after_reading_the_turn(request: ResponseRequest) -> str | None:
        committed_at_generation.append(await harness.turn_store.get_turn_record(event.event_id))
        return await generate_response(request)

    monkeypatch.setattr(TurnRecordStore, "write", write_with_barrier)
    monkeypatch.setattr(harness.runner, "generate_response", generate_after_reading_the_turn)
    delivery = asyncio.create_task(harness.deliver(room, event))
    try:
        await asyncio.wait_for(pending_write_started.wait(), timeout=5)
        assert harness.runner.requests == []
    finally:
        release_pending_write.set()

    await asyncio.wait_for(delivery, timeout=5)
    await harness.runner.settle_inbox_responses()

    assert len(harness.runner.requests) == 1
    (pending,) = committed_at_generation
    assert pending is not None
    assert pending.completed is False
    assert pending.response_owner == "general"
    assert pending.history_scope is not None
    assert pending.conversation_target == harness.runner.requests[0].response_envelope.target
    persisted = await harness.turn_store.get_turn_record(event.event_id)
    assert persisted is not None
    assert persisted.completed is True


def _is_pending_write_for(operation: object, args: tuple[object, ...], event_id: str) -> bool:
    """Return whether one turn-row write is the pending write of a turn that indexes this event."""
    if operation is not turn_rows.record_pending_turn:
        return False
    record = args[0]
    assert isinstance(record, TurnRecord)
    return event_id in record.indexed_event_ids


def _scheduled_fire_event(
    config: Config,
    *,
    extra_content: dict[str, Any],
    event_id: str = "$scheduled:localhost",
    new_thread: bool = False,
) -> nio.RoomMessageText:
    """Build a self-authored scheduled-fire event as the scheduling executor sends it."""
    content: dict[str, Any] = {
        "body": "Poll the queue" if new_thread else "⏰ [Automated Task]\nPoll the queue",
        "msgtype": "m.text",
        constants.SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND,
        constants.ORIGINAL_SENDER_KEY: _SENDER,
        **extra_content,
    }
    if new_thread:
        content[constants.PER_FIRE_THREAD_ROOT_KEY] = True
    return nio.RoomMessageText.from_dict(
        {
            "content": content,
            "event_id": event_id,
            "sender": _entity_user_id(config, "general"),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )


def _silent_schedule_event(
    config: Config,
    *,
    extra_content: dict[str, Any],
    event_id: str = "$silent-schedule:localhost",
) -> nio.RoomMessageText:
    """Build the message-shaped event journal dispatch gives turn ingress."""
    return nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "Poll the queue without posting the trigger",
                "msgtype": "m.text",
                constants.SOURCE_KIND_KEY: SILENT_SCHEDULE_SOURCE_KIND,
                constants.ORIGINAL_SENDER_KEY: _SENDER,
                **extra_content,
            },
            "event_id": event_id,
            "sender": _entity_user_id(config, "general"),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )


def _silent_schedule_trigger_event(
    config: Config,
    *,
    event_id: str = "$silent-schedule-trigger:localhost",
    extra_content: Mapping[str, Any] | None = None,
) -> nio.UnknownEvent:
    """Build the custom event admitted before message-shaped dispatch."""
    event = nio.Event.parse_event(
        {
            "content": {
                "body": "Poll the queue without posting the trigger",
                constants.SOURCE_KIND_KEY: SILENT_SCHEDULE_SOURCE_KIND,
                constants.ORIGINAL_SENDER_KEY: _SENDER,
                **(extra_content or {}),
            },
            "event_id": event_id,
            "sender": _entity_user_id(config, "general"),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": content_keys.SILENT_SCHEDULE_EVENT_TYPE,
        },
    )
    assert isinstance(event, nio.UnknownEvent)
    return event


def _single_agent_config(tmp_path: Path, thread_mode: str) -> Config:
    """One-agent config with the given thread mode, bound to isolated runtime paths."""
    return bind_runtime_paths(
        Config(agents={"general": AgentConfig(display_name="General", thread_mode=thread_mode)}),
        test_runtime_paths(tmp_path / "runtime"),
    )


def _membership_single_agent_config(tmp_path: Path) -> Config:
    """One agent whose current room membership is its only human access clause."""
    return bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General",
                    access=ResponderAccessConfig(
                        current_room_members=True,
                        members_of_rooms=[],
                    ),
                ),
            },
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("model", "expected_model"), [("cheap", "cheap"), (None, None), ("", None), (5, None)])
async def test_scheduled_fire_history_limit_reaches_response_request(
    config: Config,
    tmp_path: Path,
    model: object,
    expected_model: str | None,
) -> None:
    """The history limit annotated on a trusted scheduled fire lands on the ResponseRequest."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _scheduled_fire_event(
        config,
        extra_content={content_keys.SCHEDULED_HISTORY_LIMIT_KEY: 3, content_keys.SCHEDULED_MODEL_KEY: model},
    )

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.scheduled_history_budget == ScheduledHistoryBudget(
        limit=3,
        source_event_id="$scheduled:localhost",
    )
    assert request.response_envelope.origin.intent is TurnIntent.SCHEDULED_FIRE
    assert request.scheduled_model == expected_model


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_scheduled_fire_rechecks_membership_after_requester_revocation(tmp_path: Path) -> None:
    """A requester removed after scheduling cannot execute through the preserved identity."""
    config = _membership_single_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _scheduled_fire_event(config, extra_content={})
    responder_user_id = _entity_user_id(config, "general")
    client = make_matrix_client_mock(user_id=responder_user_id)
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[room.room_id])
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[
            nio.RoomMember(_SENDER, None, None),
            nio.RoomMember(responder_user_id, None, None),
        ],
        room_id=room.room_id,
    )
    memberships = harness.runtime.agent_reply_memberships
    await refresh_memberships(memberships, config, runtime_paths_for(config), client)
    assert harness.policy.can_reply_to_sender_in_room(_SENDER, room.room_id)

    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember(responder_user_id, None, None)],
        room_id=room.room_id,
    )
    await refresh_memberships(memberships, config, runtime_paths_for(config), client)
    room.remove_member(_SENDER)  # This bot's own sync sees the departure too.

    await harness.deliver(room, event)

    assert not harness.policy.can_reply_to_sender_in_room(_SENDER, room.room_id)
    assert harness.runner.requests == []
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("kind", ["text", "media", "edit"])
async def test_membership_uncertainty_does_not_complete_ingress(tmp_path: Path, kind: str) -> None:
    """An invalidated grant must preserve the exact admitted callback for retry."""
    config = _membership_single_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _image_event(event_id="$pending") if kind == "media" else _text_event("owed", event_id="$pending")
    if kind == "edit":
        event.source["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": "$original"}
        event.source["content"]["m.new_content"] = {"msgtype": "m.text", "body": "owed edit"}
    memberships = harness.runtime.agent_reply_memberships
    client = make_matrix_client_mock(user_id=_entity_user_id(config, "general"))
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[room.room_id])
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember(_SENDER, None, None)],
        room_id=room.room_id,
    )
    await refresh_memberships(memberships, config, runtime_paths_for(config), client)
    memberships.invalidate(config, reason="uncertain_sync_response")
    validator = harness.ingress.deps.ingress
    with pytest.raises(ReplyMembershipPendingError):
        await validator.precheck_event(
            room,
            event,
            validator.classify(event, room_id=room.room_id),
            is_edit=kind == "edit",
        )
    dispatcher = _obligation_runner(
        harness,
        tracking_path=tmp_path / "dispatch-tracking",
        matrix_user_id=_entity_user_id(config, "general"),
        entity_name="general",
        room=room,
    )
    await admit_dispatch_event(
        dispatcher,
        room,
        event,
        EventKind.MEDIA if kind == "media" else EventKind.MESSAGE,
        EventClass.ACTIONABLE,
    )
    before = await dispatcher.store.pending()
    await dispatcher.drain_once()
    assert await dispatcher.store.pending() == before
    assert await harness.turn_store.get_turn_record(event.event_id) is None
    assert harness.runner.requests == []
    await refresh_memberships(memberships, config, runtime_paths_for(config), client)
    assert await validator.precheck_event(
        room,
        event,
        validator.classify(event, room_id=room.room_id),
        is_edit=kind == "edit",
    )
    client.joined_members.return_value = nio.JoinedMembersResponse(members=[], room_id=room.room_id)
    await refresh_memberships(memberships, config, runtime_paths_for(config), client)
    room.remove_member(_SENDER)  # This bot's own sync sees the departure too.
    dispatcher.start()
    try:
        async with asyncio.timeout(5):
            while await dispatcher.store.is_pending(event.event_id):  # noqa: ASYNC110 - journal settlement has no event signal
                await asyncio.sleep(0.01)
    finally:
        await dispatcher.stop()
    assert await dispatcher.store.pending() == ()
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id)
    assert harness.runner.requests == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("steward", [None, ROUTER_AGENT_NAME, "general"], ids=["answerer", "owner", "candidate"])
@pytest.mark.parametrize("joined", [True, False], ids=["join-published", "proven-denial"])
async def test_first_message_after_joining_waits_for_the_router_to_apply_the_join(
    tmp_path: Path,
    steward: str | None,
    *,
    joined: bool,
) -> None:
    """An answering bot or routing steward cannot settle a denial before the observing bot catches up."""
    config = _membership_single_agent_config(tmp_path)
    if steward is not None:
        router_access = config.agents["general"].access
        config.router = RouterConfig(access=router_access)
        config.agents["general"].access = ResponderAccessConfig(users=[_OWNER])
    agent_name = steward or "general"
    harness = _build_harness(config, tmp_path, agent_name=agent_name)
    assert isinstance(harness.runtime.orchestrator, ReadyRuntime)
    harness.runtime.orchestrator.steward = steward
    room = _room_with_members(config, agent_name)  # this bot's sync already shows the join
    event = _text_event("hello", event_id="$first")
    memberships = harness.runtime.agent_reply_memberships
    client = make_matrix_client_mock(user_id=_entity_user_id(config, "general"))
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[room.room_id])
    client.joined_members.return_value = nio.JoinedMembersResponse(members=[], room_id=room.room_id)
    await refresh_memberships(memberships, config, runtime_paths_for(config), client)
    validator = harness.ingress.deps.ingress

    def router_applies_join(user_id: str) -> None:
        join = nio.RoomMemberEvent.from_dict(
            {
                "type": "m.room.member",
                "event_id": f"$join-{user_id}",
                "sender": user_id,
                "state_key": user_id,
                "origin_server_ts": 1,
                "content": {"membership": "join"},
            },
        )
        assert isinstance(join, nio.RoomMemberEvent)
        assert memberships.apply_member_event(config, room.room_id, join, control_user_id=client.user_id)

    # The check settles in the same callback once the router catches up, instead of failing it into a journal retry.
    precheck = asyncio.create_task(
        validator.precheck_event(room, event, validator.classify(event, room_id=room.room_id)),
    )
    await asyncio.sleep(0)
    assert not precheck.done()
    router_applies_join("@someone_else:localhost")  # a publication that still lacks the sender
    await asyncio.sleep(0)
    assert not precheck.done()
    assert await harness.turn_store.get_turn_record(event.event_id) is None
    if joined:
        router_applies_join(_SENDER)
    else:
        room.remove_member(_SENDER)
        router_applies_join("@second-bystander:localhost")

    assert await asyncio.wait_for(precheck, timeout=5) is joined
    assert await harness.turn_store.is_handled(room.room_id, event.event_id) is not joined


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("joined", [True, False], ids=["join-published", "proven-denial"])
async def test_first_untargeted_command_waits_for_the_router_to_apply_the_join(
    config: Config,
    tmp_path: Path,
    *,
    joined: bool,
) -> None:
    """An agent may answer the sender, but cannot settle an untargeted command until routing access resolves."""
    with_responder_access(config, "general", users=[_SENDER])
    with_responder_access(config, ROUTER_AGENT_NAME, current_room_members=True)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    room.members_synced = True  # This agent's sync already shows the join.
    event = _text_event("!help", event_id="$first-command")
    memberships = harness.runtime.agent_reply_memberships
    observer_id = _entity_user_id(config, ROUTER_AGENT_NAME)
    observer = make_matrix_client_mock(user_id=observer_id)
    observer.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[room.room_id])
    observer.joined_members.return_value = joined_members_response(room.room_id, observer_id, room.own_user_id)
    await refresh_memberships(memberships, config, runtime_paths_for(config), observer)

    dispatcher = _obligation_runner(
        harness,
        tracking_path=tmp_path / "dispatch-tracking",
        matrix_user_id=room.own_user_id,
        entity_name="general",
        room=room,
    )
    journal = harness.runtime.orchestrator.event_journal_store()
    await admit_dispatch_event(dispatcher, room, event, EventKind.MESSAGE, EventClass.ACTIONABLE)
    executor = harness.dispatcher.deps.command_executor
    with patch.object(executor, "execute", wraps=executor.execute) as execute:
        assert await dispatcher.drain_once() == 1
        assert await dispatcher.store.is_pending(event.event_id)
        assert await journal.room_event_owner(room.room_id, event.event_id, "command") is None
        execute.assert_not_awaited()

        if joined:
            assert memberships.apply_member_event(
                config,
                room.room_id,
                member_event(_SENDER, "join"),
                control_user_id=observer_id,
            )
        else:
            room.remove_member(_SENDER)  # The agent no longer sees a join the observer needs to catch up to.
        await _settle_dispatcher(harness, dispatcher)
        assert await dispatcher.drain_once() == 0

    assert not await dispatcher.store.is_pending(event.event_id)
    expected_owner = f"{room.own_user_id} untargeted" if joined else None
    assert await journal.room_event_owner(room.room_id, event.event_id, "command") == expected_owner
    assert execute.await_count == len(harness.gateway.sent) == int(joined)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_thread_command_waits_for_another_responders_membership_grant(config: Config, tmp_path: Path) -> None:
    """An observer lag must not turn two in-thread agents into one command target that bypasses router access."""
    with_responder_access(config, "general", users=[_SENDER])
    with_responder_access(config, "research", current_room_members=True)
    with_responder_access(config, ROUTER_AGENT_NAME, users=[_OWNER])
    general_id = _entity_user_id(config, "general")
    research_id = _entity_user_id(config, "research")
    history = thread_history_result(
        [
            make_visible_message(body="please help", event_id=_THREAD_ROOT),
            make_visible_message(sender=general_id, body="sure", timestamp=1_000_001),
            make_visible_message(sender=research_id, body="I can help too", timestamp=1_000_002),
        ],
        is_full_history=True,
    )
    harness = _build_harness(config, tmp_path, thread_history=history)
    room = _joined_room(config, "general", "research", ROUTER_AGENT_NAME)
    event = _text_event("!help", thread_id=_THREAD_ROOT, origin_server_ts=1_000_003)
    memberships = harness.runtime.agent_reply_memberships
    observer_id = _entity_user_id(config, ROUTER_AGENT_NAME)
    observer = make_matrix_client_mock(user_id=observer_id)
    observer.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[room.room_id])
    observer.joined_members.return_value = joined_members_response(room.room_id, observer_id, general_id, research_id)
    await refresh_memberships(memberships, config, runtime_paths_for(config), observer)
    assert not memberships.grants_pending(config, joined_rooms=(), current_room_id=room.room_id)
    journal = harness.runtime.orchestrator.event_journal_store()

    with pytest.raises(ReplyMembershipPendingError):
        await harness.ingress.handle_text_event(room, event)

    assert await journal.room_event_owner(room.room_id, event.event_id, "command") is None
    assert harness.gateway.sent == []
    assert harness.ignored_dispatch_sources == []
    assert not harness.turn_store.has_live_turn_claim(event.event_id)

    assert memberships.apply_member_event(
        config,
        room.room_id,
        member_event(_SENDER, "join"),
        control_user_id=observer_id,
    )
    candidates = await harness.policy.responder_candidates_for_room(room, _SENDER)
    assert {candidate.full_id for candidate in candidates} == {general_id, research_id}
    outcome = await harness.ingress.handle_text_event(room, event)

    assert outcome is TurnDispatchOutcome.INTENTIONALLY_IGNORED
    assert await journal.room_event_owner(room.room_id, event.event_id, "command") is None
    assert harness.gateway.sent == []
    assert harness.ignored_dispatch_sources == [(event.event_id,)]


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_message_checked_during_a_membership_refresh_passes_when_the_refresh_publishes(tmp_path: Path) -> None:
    """A grant awaiting the router's authoritative refresh settles in the same callback once the refresh lands."""
    config = _membership_single_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("owed", event_id="$during-refresh")
    memberships = harness.runtime.agent_reply_memberships
    client = make_matrix_client_mock(user_id=_entity_user_id(config, "general"))
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[room.room_id])
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember(_SENDER, None, None)],
        room_id=room.room_id,
    )
    await refresh_memberships(memberships, config, runtime_paths_for(config), client)
    memberships.invalidate(config, reason="uncertain_sync_response")
    validator = harness.ingress.deps.ingress

    precheck = asyncio.create_task(
        validator.precheck_event(room, event, validator.classify(event, room_id=room.room_id)),
    )
    await asyncio.sleep(0)
    assert not precheck.done()
    await refresh_memberships(memberships, config, runtime_paths_for(config), client)

    assert await asyncio.wait_for(precheck, timeout=5) is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_departed_sender_is_denied_once_this_agent_sees_the_leave(tmp_path: Path) -> None:
    """When the router applies a leave first, this agent's stale roster only delays the denial."""
    config = _membership_single_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")  # this agent has not seen the leave yet
    event = _text_event("sent before leaving", event_id="$late")
    memberships = harness.runtime.agent_reply_memberships
    client = make_matrix_client_mock(user_id=_entity_user_id(config, "general"))
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[room.room_id])
    client.joined_members.return_value = nio.JoinedMembersResponse(members=[], room_id=room.room_id)
    await refresh_memberships(memberships, config, runtime_paths_for(config), client)
    validator = harness.ingress.deps.ingress

    with pytest.raises(ReplyMembershipPendingError):
        await validator.precheck_event(room, event, validator.classify(event, room_id=room.room_id))
    assert await harness.turn_store.get_turn_record(event.event_id) is None
    assert harness.runner.requests == []

    room.remove_member(_SENDER)  # this agent's sync delivers the leave

    assert not await validator.precheck_event(room, event, validator.classify(event, room_id=room.room_id))
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id)
    assert harness.runner.requests == []


@pytest.mark.asyncio
async def test_scheduled_router_handoff_history_limit_reaches_response_request(
    config: Config,
    tmp_path: Path,
) -> None:
    """A trusted router handoff preserves the scheduled fire's history cap for the target agent."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "@general could you help with this?",
                "msgtype": "m.text",
                constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                constants.ORIGINAL_SENDER_KEY: _SENDER,
                content_keys.SCHEDULED_HISTORY_LIMIT_KEY: 2,
                "com.mindroom.scheduled_model": "cheap",
                "m.relates_to": {"m.in_reply_to": {"event_id": "$scheduled:localhost"}},
            },
            "event_id": "$scheduled-router-handoff:localhost",
            "sender": _entity_user_id(config, ROUTER_AGENT_NAME),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.scheduled_history_budget == ScheduledHistoryBudget(
        limit=2,
        source_event_id="$scheduled:localhost",
    )
    assert request.response_envelope.origin.intent is TurnIntent.ROUTER_HANDOFF
    assert request.scheduled_model == "cheap"


@pytest.mark.asyncio
async def test_scheduled_router_handoff_for_a_bot_account_keeps_model_and_history_limit(tmp_path: Path) -> None:
    """The router's relay of a task a bot account scheduled keeps the task's model and history cap."""
    bot_account = "@telegram:localhost"
    config = bind_runtime_paths(
        Config(agents={"general": AgentConfig(display_name="General")}, bot_accounts=[bot_account]),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "@general ⏰ [Automated Task]\nPoll the queue",
                "msgtype": "m.text",
                constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                constants.ORIGINAL_SENDER_KEY: bot_account,
                content_keys.SCHEDULED_HISTORY_LIMIT_KEY: 2,
                content_keys.SCHEDULED_MODEL_KEY: "cheap",
                "m.relates_to": {"m.in_reply_to": {"event_id": "$scheduled:localhost"}},
            },
            "event_id": "$scheduled-router-handoff:localhost",
            "sender": _entity_user_id(config, ROUTER_AGENT_NAME),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.response_envelope.requester_id == bot_account
    assert request.scheduled_history_budget == ScheduledHistoryBudget(
        limit=2,
        source_event_id="$scheduled:localhost",
    )
    assert request.scheduled_model == "cheap"


@pytest.mark.asyncio
async def test_router_relay_keeps_original_alias_unsettled_through_gate_handoff(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The routed source alias stays claimed while dispatch normalizes the relay."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    original_event_id = "$routed-original:localhost"
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "@general could you help with this?",
                "msgtype": "m.text",
                constants.ORIGINAL_SENDER_KEY: _SENDER,
                constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                "m.relates_to": {
                    "rel_type": "m.thread",
                    "event_id": _THREAD_ROOT,
                    "m.in_reply_to": {"event_id": original_event_id},
                },
            },
            "event_id": "$router-relay:localhost",
            "sender": _entity_user_id(config, ROUTER_AGENT_NAME),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )
    normalization_started = asyncio.Event()
    release_normalization = asyncio.Event()
    resolve_text_event = InboundTurnNormalizer.resolve_text_event

    async def normalize_with_barrier(
        normalizer: InboundTurnNormalizer,
        request: TextNormalizationRequest,
    ) -> PreparedIngress:
        normalization_started.set()
        await release_normalization.wait()
        return await resolve_text_event(normalizer, request)

    monkeypatch.setattr(InboundTurnNormalizer, "resolve_text_event", normalize_with_barrier)
    delivery = asyncio.create_task(harness.deliver(room, event))
    await normalization_started.wait()

    try:
        assert harness.turn_store.has_live_turn_claim(original_event_id)
    finally:
        release_normalization.set()
        await delivery
    assert not harness.turn_store.has_live_turn_claim(original_event_id)


@pytest.mark.asyncio
async def test_scheduled_new_thread_survives_router_handoff_in_room_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A router relay preserves the scheduled fire's per-fire thread and session."""
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General", thread_mode="room"),
                "research": AgentConfig(display_name="Research"),
            },
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    scheduled_event = _scheduled_fire_event(
        config,
        extra_content={content_keys.SCHEDULED_MODEL_KEY: "cheap"},
        new_thread=True,
    )
    router_harness = _build_harness(config, tmp_path / "router", agent_name=ROUTER_AGENT_NAME)

    async def _route_to_general(*_args: object, **_kwargs: object) -> ResponderSelection:
        return ResponderSelection("general")

    monkeypatch.setattr("mindroom.router.relay.suggest_responder_for_message", _route_to_general)

    await router_harness.deliver(room, scheduled_event)

    assert router_harness.gateway.sent == []
    [route] = router_harness.gateway.routes
    assert route[content_keys.ROUTE_EVENT_TYPE] == {
        "entity": _entity_user_id(config, "general"),
        "event_ids": [scheduled_event.event_id],
        "thread_id": scheduled_event.event_id,
        "has_media": False,
    }
    # The route carries the prompt its steward read, the task's own text.
    assert route["body"] == scheduled_event.body
    assert route[constants.SOURCE_KIND_KEY] == TRUSTED_INTERNAL_RELAY_SOURCE_KIND
    assert route[content_keys.SCHEDULED_MODEL_KEY] == "cheap"
    assert route[constants.PER_FIRE_THREAD_ROOT_KEY] is True
    assert route[constants.PER_FIRE_THREAD_ROOT_EVENT_ID_KEY] == scheduled_event.event_id

    relay_event = _route_as_delivered(config, route, steward=ROUTER_AGENT_NAME)
    agent_harness = _build_harness(config, tmp_path / "agent")

    await agent_harness.deliver(room, relay_event)

    assert len(agent_harness.runner.requests) == 1
    assert agent_harness.runner.requests[0].scheduled_model == "cheap"
    target = agent_harness.runner.requests[0].response_envelope.target
    assert target.resolved_thread_id == scheduled_event.event_id
    assert target.session_id == f"{_ROOM_ID}:{scheduled_event.event_id}"


@pytest.mark.asyncio
async def test_scheduled_fire_without_annotation_keeps_full_history(config: Config, tmp_path: Path) -> None:
    """A scheduled fire without the annotation must not cap history for that turn."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _scheduled_fire_event(config, extra_content={})

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    assert harness.runner.requests[0].scheduled_history_budget is None


@pytest.mark.asyncio
async def test_a_hook_dispatch_carries_its_per_run_model(config: Config, tmp_path: Path) -> None:
    """Built-in automations post hook dispatches, so the per-run model they annotate reaches the request."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _scheduled_fire_event(
        config,
        extra_content={
            constants.SOURCE_KIND_KEY: HOOK_DISPATCH_SOURCE_KIND,
            content_keys.SCHEDULED_HISTORY_LIMIT_KEY: 3,
            content_keys.SCHEDULED_MODEL_KEY: "cheap",
        },
    )

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.response_envelope.origin.intent is TurnIntent.HOOK_DISPATCH
    assert request.scheduled_model == "cheap"
    assert request.scheduled_history_budget is None


@pytest.mark.asyncio
@pytest.mark.parametrize("source_kind", [SCHEDULED_SOURCE_KIND, HOOK_DISPATCH_SOURCE_KIND])
async def test_user_message_cannot_spoof_scheduled_history_limit(
    config: Config,
    tmp_path: Path,
    source_kind: str,
) -> None:
    """History-limit and model annotations on untrusted user messages are ignored."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "please summarize the build failure",
                "msgtype": "m.text",
                constants.SOURCE_KIND_KEY: source_kind,
                content_keys.SCHEDULED_HISTORY_LIMIT_KEY: 0,
                "com.mindroom.scheduled_model": "cheap",
            },
            "event_id": _EVENT_ID,
            "sender": _SENDER,
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.scheduled_history_budget is None
    assert request.response_envelope.origin.intent is TurnIntent.USER_MESSAGE
    assert request.scheduled_model is None


@pytest.mark.asyncio
@pytest.mark.parametrize("thread_mode", ["thread", "room"])
async def test_scheduled_fire_response_starts_per_fire_thread_session(tmp_path: Path, thread_mode: str) -> None:
    """A room-level scheduled fire roots a per-fire thread and session in both thread modes."""
    config = _single_agent_config(tmp_path, thread_mode)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _scheduled_fire_event(config, extra_content={}, new_thread=True)

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    target = harness.runner.requests[0].response_envelope.target
    assert target.resolved_thread_id == "$scheduled:localhost"
    assert target.session_id == f"{_ROOM_ID}:$scheduled:localhost"


@pytest.mark.asyncio
async def test_room_mode_scheduled_fire_is_planned_with_its_own_thread_history(tmp_path: Path) -> None:
    """A room-mode agent's per-fire thread is where it answers, so its context reads that thread."""
    config = _single_agent_config(tmp_path, "room")
    fire_thread = thread_history_result(
        [make_visible_message(sender=_SENDER, body="Poll the queue", event_id="$scheduled:localhost")],
        is_full_history=True,
    )
    harness = _build_harness(config, tmp_path, thread_history=fire_thread)
    room = _room_with_members(config, "general")

    await harness.deliver(room, _scheduled_fire_event(config, extra_content={}, new_thread=True))

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.response_envelope.target.source_thread_id == "$scheduled:localhost"
    assert [message.event_id for message in request.thread_history] == ["$scheduled:localhost"]


@pytest.mark.asyncio
async def test_a_threaded_turn_replayed_after_the_room_switched_to_room_mode_is_answered_and_planned_at_room_level(
    tmp_path: Path,
) -> None:
    """Context follows the target: neither may name the persisted thread while the other answers in the room."""
    config = _single_agent_config(tmp_path, "room")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")

    prepared = await harness.dispatcher._prepare_dispatch(
        make_test_turn(
            room,
            _text_event("hello", thread_id=_THREAD_ROOT),
            _SENDER,
            # Decided by ingress while the room was still in thread mode.
            coalescing_key=requester_coalescing_key(_ROOM_ID, _THREAD_ROOT, _SENDER),
        ),
    )

    assert prepared is not None
    assert prepared.target.resolved_thread_id is None
    assert (prepared.context.is_thread, prepared.context.thread_id) == (False, None)


@pytest.mark.asyncio
async def test_external_trigger_fire_response_starts_per_fire_thread_session(tmp_path: Path) -> None:
    """A room-level external trigger delivery roots a per-fire thread and session in room mode."""
    config = _single_agent_config(tmp_path, "room")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "@general poll the webhook queue",
                "msgtype": "m.text",
                constants.SOURCE_KIND_KEY: EXTERNAL_TRIGGER_SOURCE_KIND,
                constants.ORIGINAL_SENDER_KEY: _SENDER,
                constants.PER_FIRE_THREAD_ROOT_KEY: True,
            },
            "event_id": "$trigger:localhost",
            "sender": _entity_user_id(config, "general"),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    target = harness.runner.requests[0].response_envelope.target
    assert target.resolved_thread_id == "$trigger:localhost"
    assert target.session_id == f"{_ROOM_ID}:$trigger:localhost"


@pytest.mark.asyncio
async def test_consecutive_scheduled_fires_resolve_distinct_sessions(tmp_path: Path) -> None:
    """Two fires of one recurring room-mode schedule never share a thread root or session."""
    config = _single_agent_config(tmp_path, "room")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")

    await harness.deliver(
        room,
        _scheduled_fire_event(config, extra_content={}, event_id="$fire-one:localhost", new_thread=True),
    )
    await harness.deliver(
        room,
        _scheduled_fire_event(config, extra_content={}, event_id="$fire-two:localhost", new_thread=True),
    )

    assert len(harness.runner.requests) == 2
    first_target = harness.runner.requests[0].response_envelope.target
    second_target = harness.runner.requests[1].response_envelope.target
    assert first_target.resolved_thread_id == "$fire-one:localhost"
    assert second_target.resolved_thread_id == "$fire-two:localhost"
    assert first_target.session_id == f"{_ROOM_ID}:$fire-one:localhost"
    assert second_target.session_id == f"{_ROOM_ID}:$fire-two:localhost"
    assert first_target.session_id != second_target.session_id


@pytest.mark.asyncio
async def test_concurrent_scheduled_fires_use_distinct_coalescing_threads(tmp_path: Path) -> None:
    """Concurrent per-fire deliveries receive distinct keys before entering the gate."""
    config = _single_agent_config(tmp_path, "room")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    first_event = _scheduled_fire_event(
        config,
        extra_content={},
        event_id="$fire-one:localhost",
        new_thread=True,
    )
    second_event = _scheduled_fire_event(
        config,
        extra_content={},
        event_id="$fire-two:localhost",
        new_thread=True,
    )

    first_thread_id, second_thread_id = await asyncio.gather(
        harness.ingress.deps.resolver.coalescing_thread_id(room, first_event),
        harness.ingress.deps.resolver.coalescing_thread_id(room, second_event),
    )

    assert first_thread_id == first_event.event_id
    assert second_thread_id == second_event.event_id
    assert first_thread_id != second_thread_id


@pytest.mark.asyncio
async def test_scheduled_fire_into_persisted_thread_keeps_thread_session(config: Config, tmp_path: Path) -> None:
    """A scheduled fire delivered into its persisted thread keeps that thread's session."""
    persisted_thread_history = thread_history_result(
        [
            make_visible_message(
                sender=_SENDER,
                body="original schedule request",
                event_id=_THREAD_ROOT,
                timestamp=500_000,
            ),
        ],
        is_full_history=True,
    )
    harness = _build_harness(config, tmp_path, thread_history=persisted_thread_history)
    room = _room_with_members(config, "general")
    event = _scheduled_fire_event(
        config,
        extra_content={"m.relates_to": {"rel_type": "m.thread", "event_id": _THREAD_ROOT}},
        event_id="$scheduled-in-thread:localhost",
    )

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    target = harness.runner.requests[0].response_envelope.target
    assert target.resolved_thread_id == _THREAD_ROOT
    assert target.session_id == f"{_ROOM_ID}:{_THREAD_ROOT}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source_kind", "rel_type"),
    [(SILENT_SCHEDULE_SOURCE_KIND, "m.thread"), (REACTIVE_TRIGGER_SOURCE_KIND, "m.reference")],
)
async def test_silent_wake_in_existing_thread_keeps_thread_session(
    tmp_path: Path,
    source_kind: str,
    rel_type: str,
) -> None:
    """A silent reference (or legacy thread relation) targets the thread even in room mode."""
    config = _single_agent_config(tmp_path, "room")
    thread_history = thread_history_result(
        [
            make_visible_message(
                sender=_SENDER,
                body="original schedule request",
                event_id=_THREAD_ROOT,
                timestamp=500_000,
            ),
        ],
        is_full_history=True,
    )
    harness = _build_harness(config, tmp_path, thread_history=thread_history)
    room = _room_with_members(config, "general")
    relation = {"rel_type": rel_type, "event_id": _THREAD_ROOT}
    event = _silent_schedule_trigger_event(
        config,
        extra_content={
            "m.relates_to": relation,
            constants.SOURCE_KIND_KEY: source_kind,
            content_keys.SILENT_SCHEDULE_CLEARTEXT_KEY: True,
            content_keys.SILENT_SCHEDULE_RUN_CONTENT_KEY: {"task_id": "poll"},
        },
    )
    dispatcher = _obligation_runner(
        harness,
        tracking_path=tmp_path / "dispatch-tracking",
        matrix_user_id=_entity_user_id(config, "general"),
        entity_name="general",
        room=room,
    )
    await admit_dispatch_event(dispatcher, room, event, EventKind.SCHEDULE_TRIGGER, EventClass.ACTIONABLE)
    await dispatcher.drain_once()
    await harness.gate.drain_all()
    await harness.runner.settle_inbox_responses()

    [request] = harness.runner.requests
    assert event.source["content"]["m.relates_to"] == relation
    assert request.silent_schedule == {"task_id": "poll", "trigger_event_id": event.event_id, "thread_id": _THREAD_ROOT}
    envelope = request.response_envelope
    assert envelope.source_kind == source_kind
    assert envelope.origin.silent
    assert envelope.target.reply_to_event_id is None
    assert envelope.target.source_thread_id == _THREAD_ROOT
    assert envelope.target.resolved_thread_id == _THREAD_ROOT
    assert envelope.target.session_id == f"{_ROOM_ID}:{_THREAD_ROOT}"


@pytest.mark.asyncio
async def test_room_level_silent_schedule_trigger_never_replies_to_hidden_source(tmp_path: Path) -> None:
    """A relation-free hidden trigger must select the room without rooting a thread or reply."""
    config = _single_agent_config(tmp_path, "thread")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _silent_schedule_event(config, extra_content={content_keys.SCHEDULED_MODEL_KEY: "cheap"})

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    assert harness.runner.requests[0].scheduled_model == "cheap"
    envelope = harness.runner.requests[0].response_envelope
    assert envelope.source_kind == SILENT_SCHEDULE_SOURCE_KIND
    assert envelope.target.source_thread_id is None
    assert envelope.target.resolved_thread_id is None
    assert envelope.target.reply_to_event_id is None
    assert envelope.target.is_room_mode is True
    assert envelope.target.session_id == _ROOM_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("source_kind", [SILENT_SCHEDULE_SOURCE_KIND, REACTIVE_TRIGGER_SOURCE_KIND])
async def test_a_routed_room_level_silent_wake_stays_quiet_and_replies_to_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source_kind: str,
) -> None:
    """A steward's route preserves a silent wake's delivery policy, requester, and provenance."""
    config = _two_agent_config(tmp_path)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    steward = _build_harness(config, tmp_path / "steward", agent_name=ROUTER_AGENT_NAME)
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("research")),
    )

    task = {"task_id": "poll", "description": "Check for changes"}
    event = _silent_schedule_event(
        config,
        extra_content={
            constants.SOURCE_KIND_KEY: source_kind,
            content_keys.SILENT_SCHEDULE_CLEARTEXT_KEY: True,
            content_keys.SILENT_SCHEDULE_RUN_CONTENT_KEY: task,
        },
    )
    await steward.deliver(room, event)

    assert steward.runner.requests == []
    [route] = steward.gateway.routes
    assert route[content_keys.SILENT_SCHEDULE_CLEARTEXT_KEY] is route[content_keys.SUPPRESS_PUSH_KEY] is True
    assert route[constants.AUTOMATION_ORIGIN_KEY] == route[constants.SOURCE_KIND_KEY] == source_kind
    assert "m.relates_to" not in route
    responder = _build_harness(config, tmp_path / "responder", agent_name="research")

    await responder.deliver(room, _route_as_delivered(config, route, steward=ROUTER_AGENT_NAME))

    [request] = responder.runner.requests
    assert request.user_id == _SENDER
    assert request.silent_schedule == {**task, "trigger_event_id": event.event_id}
    assert request.quiet is True
    assert request.reply_to_event_id is None
    envelope = request.response_envelope
    assert envelope.source_kind == source_kind
    assert envelope.origin.silent
    assert envelope.origin.effective_automation_origin == source_kind
    assert envelope.origin.intent is (
        TurnIntent.SCHEDULED_FIRE if source_kind == SILENT_SCHEDULE_SOURCE_KIND else TurnIntent.EXTERNAL_TRIGGER
    )
    assert request.scheduled_history_budget is None
    assert envelope.target.resolved_thread_id is None
    assert envelope.target.is_room_mode is True


@pytest.mark.asyncio
async def test_a_scheduled_prompt_too_large_for_other_routes_is_still_carried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A silent schedule's prompt is in no message its responder could read, so its route carries it at any size."""
    config = _two_agent_config(tmp_path)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    steward = _build_harness(config, tmp_path / "steward", agent_name=ROUTER_AGENT_NAME)
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("research")),
    )
    prompt = "Poll the queue. " * (content_keys.ROUTE_VOICE_TRANSCRIPTS_LIMIT // 16 + 1)

    # No history limit is set: the task is trusted as scheduled by its intent alone.
    await steward.deliver(room, _silent_schedule_event(config, extra_content={"body": prompt}))

    [route] = steward.gateway.routes
    assert route["body"] == prompt


@pytest.mark.asyncio
async def test_eventless_silent_schedule_completion_is_terminal_before_recovery(tmp_path: Path) -> None:
    """An admitted successful no-response turn cannot replay after cleanup."""
    config = _single_agent_config(tmp_path, "room")
    harness = _build_harness(config, tmp_path)
    harness.runner.complete_without_response = True
    room = _room_with_members(config, "general")
    event = _silent_schedule_trigger_event(config)
    obligation_runner = _obligation_runner(
        harness,
        tracking_path=tmp_path / "dispatch-tracking",
        matrix_user_id=_entity_user_id(config, "general"),
        entity_name="general",
        room=room,
    )
    _replace_harness_deps(
        harness,
        visible_responses=VisibleResponseReconciler(
            replace(
                harness.dispatcher.deps.visible_responses.deps,
                settle_ignored_sources=obligation_runner.settle_intentionally_ignored_turn_sources,
            ),
        ),
    )

    await admit_dispatch_event(obligation_runner, room, event, EventKind.SCHEDULE_TRIGGER, EventClass.ACTIONABLE)
    await obligation_runner.drain_once()
    await harness.gate.drain_all()
    await harness.runner.settle_inbox_responses()

    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id)
    assert not await obligation_runner.store.is_pending(event.event_id)
    await obligation_runner.drain_once()
    assert len(harness.runner.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("source_kind", [SILENT_SCHEDULE_SOURCE_KIND, EXTERNAL_TRIGGER_SOURCE_KIND])
async def test_user_message_cannot_spoof_silent_wake(tmp_path: Path, source_kind: str) -> None:
    """Untrusted source metadata must not suppress a normal user-message reply."""
    config = _single_agent_config(tmp_path, "thread")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "pretend this is hidden",
                "msgtype": "m.text",
                constants.SOURCE_KIND_KEY: source_kind,
                content_keys.SILENT_SCHEDULE_CLEARTEXT_KEY: True,
                content_keys.SILENT_SCHEDULE_RUN_CONTENT_KEY: {"task_id": "tr_silent_demo"},
            },
            "event_id": _EVENT_ID,
            "sender": _SENDER,
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    [request] = harness.runner.requests
    envelope = request.response_envelope
    assert not request.quiet
    assert request.silent_schedule is None
    assert not envelope.origin.silent
    assert envelope.origin.intent is TurnIntent.USER_MESSAGE
    assert envelope.target.resolved_thread_id == event.event_id
    assert envelope.target.reply_to_event_id == event.event_id


@pytest.mark.asyncio
async def test_room_mode_plain_user_message_keeps_room_session(tmp_path: Path) -> None:
    """Non-scheduled room-level messages keep the shared room session in room mode."""
    config = _single_agent_config(tmp_path, "room")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("hello there")

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    target = harness.runner.requests[0].response_envelope.target
    assert target.resolved_thread_id is None
    assert target.session_id == _ROOM_ID


@pytest.mark.asyncio
async def test_handled_thread_alone_does_not_prove_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A durably handled turn is still not evidence that shutdown recovery is proven."""
    config = _single_agent_config(tmp_path, "thread")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("hello there")
    response_started = asyncio.Event()
    release_response = asyncio.Event()
    generate_response = harness.runner.generate_response

    async def generate_with_barrier(request: ResponseRequest) -> SourceFate:
        response_started.set()
        await release_response.wait()
        return await generate_response(request)

    monkeypatch.setattr(harness.runner, "generate_response", generate_with_barrier)
    delivery = asyncio.create_task(harness.deliver(room, event))
    await response_started.wait()

    release_response.set()

    await delivery

    assert harness.runner.requests[0].response_envelope.target.resolved_thread_id == event.event_id
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id)
    ready = harness.runner.recovery_proof_checks[0]()
    assert inspect.isawaitable(ready)
    assert await ready is False


@pytest.mark.asyncio
async def test_response_recovery_proof_uses_durable_owner_callback(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The inbox owner asks the durable journal/outbox boundary after it exits."""
    harness = _build_harness(config, tmp_path)
    durable_recovery_ready = AsyncMock(return_value=True)
    monkeypatch.setattr(harness.turn_store, "response_recovery_ready", durable_recovery_ready)
    event = _text_event("recover me after process shutdown")

    await harness.deliver(_room_with_members(config, "general"), event)

    recovery_check = harness.runner.recovery_proof_checks[0]
    ready = recovery_check()
    assert inspect.isawaitable(ready)
    assert await ready is True
    durable_recovery_ready.assert_awaited_once()


@pytest.mark.asyncio
async def test_process_shutdown_recovery_requires_exact_journal_or_outbox_owner(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A terminal response is safe only while one durable owner still owes it."""
    harness = _build_harness(config, tmp_path)
    store = harness.turn_store
    diagnostics = MagicMock()
    monkeypatch.setattr("mindroom.turn_store.logger", diagnostics)

    journal_source_id = "$journal-owned:localhost"
    journal_turn = _in_room(TurnRecord.create([journal_source_id]))
    await harness.turn_store.record_pending_turn(journal_turn)
    await harness.journal_principal.admit(
        InboundEvent(
            event_id=journal_source_id,
            room_id=_ROOM_ID,
            thread_id=journal_source_id,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender=_SENDER,
            origin_server_ts=1_000,
            source={"event_id": journal_source_id, "content": {"msgtype": "m.text", "body": "journal"}},
        ),
    )
    journal_claim = await harness.turn_store.claim(journal_turn)
    assert isinstance(journal_claim, TurnClaim)
    assert await store.response_recovery_ready(journal_turn) is False
    journal_claim.release()
    assert await store.response_recovery_ready(journal_turn) is True

    await harness.journal_principal.settle(journal_source_id)
    assert await store.response_recovery_ready(journal_turn) is False
    assert await store.response_recovery_ready(replace(journal_turn, anchor_event_id=None)) is False

    mixed_source_ids = ("$mixed-pending:localhost", "$mixed-settled:localhost")
    mixed_turn = _in_room(TurnRecord.create(mixed_source_ids))
    await harness.turn_store.record_pending_turn(mixed_turn)
    for index, source_id in enumerate(mixed_source_ids):
        await harness.journal_principal.admit(
            InboundEvent(
                event_id=source_id,
                room_id=_ROOM_ID,
                thread_id=mixed_source_ids[0],
                kind=EventKind.MESSAGE,
                event_class=EventClass.ACTIONABLE,
                sender=_SENDER,
                origin_server_ts=3_000 + index,
                source={"event_id": source_id, "content": {"msgtype": "m.text", "body": "mixed"}},
            ),
        )
    await harness.journal_principal.settle(mixed_source_ids[1])
    assert await store.response_recovery_ready(mixed_turn) is False

    outbox_source_id = "$outbox-owned:localhost"
    outbox_pending = await harness.turn_store.record_pending_turn(_in_room(TurnRecord.create([outbox_source_id])))
    assert outbox_pending is not None
    outbox_turn = outbox_pending.record
    outbox_turn_id = outbox_turn.anchor_event_id
    assert outbox_turn_id is not None
    assert outbox_turn.turn_key is not None
    await harness.journal_principal.admit(
        InboundEvent(
            event_id=outbox_source_id,
            room_id=_ROOM_ID,
            thread_id=outbox_source_id,
            kind=EventKind.MESSAGE,
            event_class=EventClass.ACTIONABLE,
            sender=_SENDER,
            origin_server_ts=2_000,
            source={"event_id": outbox_source_id, "content": {"msgtype": "m.text", "body": "outbox"}},
        ),
    )
    assert (
        await harness.journal_principal.enqueue_final_answer(
            delivery_id=outbox_turn_id,
            room_id=_ROOM_ID,
            thread_id=outbox_source_id,
            payload={"msgtype": "m.text", "body": "recoverable answer"},
            turn_key=outbox_turn.turn_key,
        )
        is not None
    )
    assert await store.response_recovery_ready(outbox_turn) is True
    await harness.journal_principal.claim_matrix_delivery(
        delivery_id=outbox_turn_id,
        stage=DeliveryStage.FINAL,
    )
    await harness.journal_principal.acknowledge_matrix_delivery(
        delivery_id=outbox_turn_id,
        stage=DeliveryStage.FINAL,
        event_id="$acknowledged:localhost",
        delivered_projections=(),
    )
    assert await store.response_recovery_ready(outbox_turn) is False
    await harness.turn_store.record_responded_turn(
        replace(
            outbox_turn,
            completed=True,
            response_event_id="$different:localhost",
        ),
    )
    assert await store.response_recovery_ready(outbox_turn) is False
    diagnostic_calls = [
        call for call in diagnostics.info.call_args_list if call.args == ("response_recovery_proof_not_ready",)
    ]
    assert [call.kwargs["reason"] for call in diagnostic_calls] == [
        "live_turn_claim",
        "missing_final_delivery",
        "missing_turn_anchor",
        "mixed_source_pending",
        "terminal_turn_mismatch",
    ]
    terminal_mismatch = diagnostic_calls[-1]
    assert terminal_mismatch.kwargs == {
        "agent": "general",
        "reason": "terminal_turn_mismatch",
        "source_event_ids": ("$outbox-owned:localhost",),
        "anchor_event_id": "$outbox-owned:localhost",
        "source_count": 1,
        "pending_source_count": 0,
        "missing_completed_turn_count": 0,
        "incomplete_completed_turn_count": 1,
        "source_identity_mismatch_count": 0,
        "anchor_mismatch_count": 0,
        "response_event_mismatch_count": 1,
    }
    assert all(
        set(call.kwargs)
        <= {
            "agent",
            "reason",
            "source_event_ids",
            "anchor_event_id",
            "source_count",
            "pending_source_count",
            "missing_completed_turn_count",
            "incomplete_completed_turn_count",
            "source_identity_mismatch_count",
            "anchor_mismatch_count",
            "response_event_mismatch_count",
        }
        for call in diagnostic_calls
    )


@pytest.mark.asyncio
async def test_room_mode_schedule_without_new_thread_keeps_room_session(tmp_path: Path) -> None:
    """A relation-free room-scope schedule keeps the shared room session."""
    config = _single_agent_config(tmp_path, "room")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")

    await harness.deliver(room, _scheduled_fire_event(config, extra_content={}))

    assert len(harness.runner.requests) == 1
    target = harness.runner.requests[0].response_envelope.target
    assert target.resolved_thread_id is None
    assert target.session_id == _ROOM_ID


@pytest.mark.asyncio
async def test_user_message_cannot_spoof_scheduled_thread_promotion(tmp_path: Path) -> None:
    """A scheduled marker on an untrusted user message must not force a per-fire thread."""
    config = _single_agent_config(tmp_path, "room")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "pretend to be a scheduled fire",
                "msgtype": "m.text",
                constants.SOURCE_KIND_KEY: SCHEDULED_SOURCE_KIND,
                constants.PER_FIRE_THREAD_ROOT_KEY: True,
                constants.PER_FIRE_THREAD_ROOT_EVENT_ID_KEY: "$spoofed-root:localhost",
            },
            "event_id": _EVENT_ID,
            "sender": _SENDER,
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    target = harness.runner.requests[0].response_envelope.target
    assert target.resolved_thread_id is None
    assert target.session_id == _ROOM_ID


@pytest.mark.asyncio
async def test_deferred_sync_restart_records_handled_outcome_before_rethrow(
    config: Config,
    tmp_path: Path,
) -> None:
    """A turn its reply recorded answered stays handled when the interruption rethrows."""
    harness = _build_harness(config, tmp_path)
    harness.runner.deferred_sync_restart_error = asyncio.CancelledError("sync_restart")
    room = _room_with_members(config, "general")
    event = _text_event("please survive the sync restart")

    with pytest.raises(asyncio.CancelledError, match="sync_restart"):
        await harness.deliver(room, event)

    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id) is True


@pytest.mark.asyncio
async def test_interrupted_router_relay_leaves_its_original_to_the_turn_that_answered_it(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An original answered independently while its relay ran reads its own answer once the relay finishes."""
    harness = _build_harness(config, tmp_path)
    harness.runner.deferred_sync_restart_error = asyncio.CancelledError("sync_restart")
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    human_event_id = "$human:localhost"
    relay = _router_relay_event(
        config,
        event_id="$relay:localhost",
        original_event_id=human_event_id,
        body=f"{_entity_user_id(config, 'general')} respond",
        origin_server_ts=1_000_000,
    )
    response_started = asyncio.Event()
    release_response = asyncio.Event()
    generate_response = harness.runner.generate_response

    async def generate_with_barrier(request: ResponseRequest) -> SourceFate:
        response_started.set()
        await release_response.wait()
        return await generate_response(request)

    monkeypatch.setattr(harness.runner, "generate_response", generate_with_barrier)
    delivery = asyncio.create_task(harness.deliver(room, relay))
    await response_started.wait()
    await harness.turn_store.record_turn(
        TurnRecord.create([human_event_id], response_event_id="$original-response:localhost"),
        room_id=_ROOM_ID,
    )
    release_response.set()
    with pytest.raises(asyncio.CancelledError, match="sync_restart"):
        await delivery

    relay_record = await harness.turn_store.get_turn_record(relay.event_id)
    assert relay_record is not None
    assert relay_record.completed is True
    human_record = await harness.turn_store.get_turn_record(human_event_id)
    assert human_record is not None
    assert human_record.source_event_ids == (human_event_id,)
    assert human_record.response_event_id == "$original-response:localhost"


@pytest.mark.asyncio
async def test_pre_lock_replacement_refusal_poisons_coalescing_drain(config: Config, tmp_path: Path) -> None:
    """A refused source callback must invalidate checkpoint certification."""
    harness = _build_harness(config, tmp_path)
    harness.runner.pre_lock_error = ResponseAdmissionRefusedError()
    room = _room_with_members(config, "general")
    event = _text_event("please survive replacement")

    await harness.ingress.handle_text_event(room, event)
    drain_result = await harness.gate.drain_all()
    await asyncio.gather(*harness.runner.inbox_tasks, return_exceptions=True)

    assert drain_result.completed is False
    assert drain_result.dispatch_failure_count == 1
    record = await harness.turn_store.get_turn_record(event.event_id)
    assert record is not None
    assert record.completed is False


@pytest.mark.asyncio
async def test_process_shutdown_refuses_text_before_pending_turn_persistence(
    config: Config,
    tmp_path: Path,
) -> None:
    """A process-fenced response stays journal-pending without creating a turn owner."""
    harness = _build_harness(config, tmp_path)
    harness.runtime.begin_process_shutdown()
    room = _room_with_members(config, "general")
    event = _text_event("retry me after process restart")

    await harness.ingress.handle_text_event(room, event)
    drain_result = await harness.gate.drain_all()

    assert drain_result.completed is False
    assert drain_result.dispatch_failure_count == 1
    assert drain_result.admission_deferred_count == 0
    assert harness.retried_dispatch_sources == [(event.event_id,)]
    assert await harness.turn_store.get_turn_record(event.event_id) is None
    assert harness.runner.inbox_tasks == []


@pytest.mark.asyncio
async def test_orderly_shutdown_defers_fenced_coalescing_source_without_failed_drain(
    config: Config,
    tmp_path: Path,
) -> None:
    """An exact process-fence refusal is a durable handoff, not a failed drain."""
    harness = _build_harness(config, tmp_path)
    harness.runtime.begin_process_shutdown()
    harness.gate._is_shutting_down = lambda: True
    room = _room_with_members(config, "general")
    event = _text_event("retry me after orderly process restart")

    await harness.ingress.handle_text_event(room, event)
    drain_result = await harness.gate.drain_all(
        shutdown_intent=ORDERLY_SHUTDOWN,
    )

    assert drain_result.completed is True
    assert drain_result.dispatch_failure_count == 0
    assert drain_result.admission_deferred_count == 1
    assert harness.retried_dispatch_sources == [(event.event_id,)]
    assert await harness.turn_store.get_turn_record(event.event_id) is None
    assert harness.runner.inbox_tasks == []
    assert harness.gateway.sent == []


@pytest.mark.asyncio
async def test_orderly_shutdown_keeps_admission_refusal_subclass_as_failed_drain(
    config: Config,
    tmp_path: Path,
) -> None:
    """Only the exact pre-owner process-fence refusal is a durable handoff."""

    class RelatedAdmissionError(ResponseAdmissionRefusedError):
        pass

    harness = _build_harness(config, tmp_path)
    harness.runner.pre_lock_error = RelatedAdmissionError()
    room = _room_with_members(config, "general")
    event = _text_event("do not reinterpret related admission failures")

    await harness.ingress.handle_text_event(room, event)
    drain_result = await harness.gate.drain_all(
        shutdown_intent=ORDERLY_SHUTDOWN,
    )
    await asyncio.gather(*harness.runner.inbox_tasks, return_exceptions=True)

    assert drain_result.completed is False
    assert drain_result.dispatch_failure_count == 1
    assert drain_result.admission_deferred_count == 0


@pytest.mark.asyncio
async def test_process_shutdown_race_refuses_owner_without_leaking_response_coroutine(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    recwarn: pytest.WarningsRecorder,
) -> None:
    """Shutdown during the pending write must not leak the unstarted response."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("fence me while my pending turn commits")
    record_pending_turn = harness.turn_store.record_pending_turn

    async def record_then_fence(turn: TurnRecord) -> turn_rows.PendingTurn | None:
        pending_turn = await record_pending_turn(turn)
        harness.runtime.begin_process_shutdown()
        return pending_turn

    monkeypatch.setattr(harness.turn_store, "record_pending_turn", record_then_fence)

    await harness.ingress.handle_text_event(room, event)
    drain_result = await harness.gate.drain_all()

    assert drain_result.completed is False
    assert drain_result.dispatch_failure_count == 1
    record = await harness.turn_store.get_turn_record(event.event_id)
    assert record is not None
    assert record.completed is False
    assert harness.runner.inbox_tasks == []
    assert not [warning for warning in recwarn if issubclass(warning.category, RuntimeWarning)]


@pytest.mark.asyncio
async def test_never_started_runner_task_releases_transferred_turn_claim(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A task cancelled before its first step must release dispatch ownership."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event("cancel my owner before the response starts")
    track_response = harness.runner.track_inbox_response

    def track_then_cancel(
        response: Coroutine[Any, Any, None],
        **kwargs: object,
    ) -> asyncio.Task[None]:
        task = track_response(response, **kwargs)
        task.cancel()
        return task

    monkeypatch.setattr(harness.runner, "track_inbox_response", track_then_cancel)

    await harness.ingress.handle_text_event(room, event)
    await harness.gate.drain_all()
    await asyncio.gather(*harness.runner.inbox_tasks, return_exceptions=True)

    assert harness.runner.claims
    assert harness.turn_store.has_live_turn_claim(event.event_id) is False


@pytest.mark.asyncio
async def test_command_turn_records_terminal_outcome_through_turn_store(config: Config, tmp_path: Path) -> None:
    """A ``!command`` turn executes on the bot it is aimed at and records a terminal TurnStore outcome.

    Command-shaped human text is a control input: it dispatches directly at
    ingress and must never enter the coalescing gate.
    """
    harness = _build_harness(config, tmp_path, agent_name="general")
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    event = _text_event("!help", event_id="$command:localhost")

    await harness.deliver(room, event)

    # Commands bypass turn-policy planning, AI execution, and the coalescing gate.
    assert harness.policy.plan_turn_calls == 0
    assert harness.runner.requests == []
    assert harness.gate_batches == []
    assert len(harness.gateway.sent) == 1
    assert "command" in harness.gateway.sent[0].response_text.lower()
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id) is True

    record = await harness.turn_store.get_turn_record(event.event_id)
    assert record is not None
    assert record.response_event_id == "$sent-1:localhost"


@pytest.mark.asyncio
async def test_command_replay_adopts_durable_response(config: Config, tmp_path: Path) -> None:
    """A command replay must reuse the response persisted before terminal settlement."""
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    event = _text_event("!help", event_id="$command-replay:localhost")
    command = command_parser.parse(event.body)
    assert command is not None
    target = harness.ingress.deps.resolver.build_message_target(
        room_id=room.room_id,
        thread_id=None,
        reply_to_event_id=event.event_id,
        event_source=event.source,
    )
    handled_turn = TurnRecord.create([event.event_id])

    with patch.object(
        harness.turn_store,
        "record_placeholder",
        wraps=harness.turn_store.record_placeholder,
    ) as record_visible_response:
        with patch.object(harness.turn_store, "record_responded_turn"):
            await harness.dispatcher.deps.command_executor.execute(
                room,
                event,
                _SENDER,
                command,
                target=target,
                handled_turn=handled_turn,
                acts_for_requester=False,
            )

        pending_turn = await harness.turn_store.get_turn_record(event.event_id)
        assert pending_turn is not None
        assert pending_turn.completed is False
        assert pending_turn.response_event_id == "$sent-1:localhost"

        await harness.dispatcher.deps.command_executor.execute(
            room,
            event,
            _SENDER,
            command,
            target=target,
            handled_turn=handled_turn,
            acts_for_requester=False,
        )

    assert record_visible_response.await_count == 2

    assert len(harness.gateway.sent) == 1
    record = await harness.turn_store.get_turn_record(event.event_id)
    assert record is not None
    assert record.completed is True
    assert record.response_event_id == "$sent-1:localhost"


@pytest.mark.asyncio
async def test_config_command_replay_recovers_confirmation_before_terminal_settlement(
    config: Config,
    tmp_path: Path,
) -> None:
    """A visible config preview is terminal only after its confirmation state is recovered."""
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    recoveries: list[tuple[str, str]] = []

    async def recover_setup(room_id: str, preview_event_id: str) -> bool:
        recoveries.append((room_id, preview_event_id))
        return True

    _replace_harness_deps(
        harness,
        command_executor=CommandTurnExecutor(
            replace(
                harness.dispatcher.deps.command_executor.deps,
                recover_config_confirmation_setup=recover_setup,
            ),
        ),
    )
    command_turn = TurnRecord.create(["$config-command"])

    recovered = await harness.dispatcher.deps.command_executor._recover_visible_response(
        room_id=_ROOM_ID,
        command_type=CommandType.CONFIG,
        command_turn=command_turn,
        response_event_id="$preview",
    )

    assert recovered is True
    assert recoveries == [(_ROOM_ID, "$preview")]
    assert await harness.turn_store.is_handled(_ROOM_ID, "$config-command")


@pytest.mark.asyncio
async def test_command_replay_does_not_repeat_mutation_after_visible_response(config: Config, tmp_path: Path) -> None:
    """A recovered command response must settle without rerunning its handler."""
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general")
    event = _text_event("!model default", event_id="$model-command-replay:localhost")
    command = command_parser.parse(event.body)
    assert command is not None
    target = harness.ingress.deps.resolver.build_message_target(
        room_id=room.room_id,
        thread_id=None,
        reply_to_event_id=event.event_id,
        event_source=event.source,
    )
    handled_turn = TurnRecord.create([event.event_id])

    with (
        patch("mindroom.commands.handler.handle_model_command", return_value=("✅ Model changed", None)) as mutate,
        patch.object(harness.turn_store, "record_responded_turn"),
    ):
        await harness.dispatcher.deps.command_executor.execute(
            room,
            event,
            _SENDER,
            command,
            target=target,
            handled_turn=handled_turn,
            acts_for_requester=False,
        )

    await harness.dispatcher.deps.command_executor.execute(
        room,
        event,
        _SENDER,
        command,
        target=target,
        handled_turn=handled_turn,
        acts_for_requester=False,
    )

    mutate.assert_called_once()
    assert len(harness.gateway.sent) == 1


@pytest.mark.asyncio
async def test_command_send_failure_keeps_turn_pending(config: Config, tmp_path: Path) -> None:
    """A command with no visible Matrix event must remain retry-owned."""
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general")
    event = _text_event("!help", event_id="$command-send-failure:localhost")
    command = command_parser.parse(event.body)
    assert command is not None
    target = harness.ingress.deps.resolver.build_message_target(
        room_id=room.room_id,
        thread_id=None,
        reply_to_event_id=event.event_id,
        event_source=event.source,
    )

    async def fail_send(_request: SendTextRequest) -> None:
        return None

    with (
        patch.object(harness.gateway, "send_text", new=fail_send),
        pytest.raises(RuntimeError, match="did not return a Matrix event ID"),
    ):
        await harness.dispatcher.deps.command_executor.execute(
            room,
            event,
            _SENDER,
            command,
            target=target,
            handled_turn=TurnRecord.create([event.event_id]),
            acts_for_requester=False,
        )

    record = await harness.turn_store.get_turn_record(event.event_id)
    assert record is not None
    assert record.completed is False
    assert record.command_result_text is None


@pytest.mark.asyncio
async def test_mutating_command_retries_checkpointed_result_without_reapplying(config: Config, tmp_path: Path) -> None:
    """A failed response send must replay the exact result, not repeat its mutation."""
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general")
    event = _text_event("!model default", event_id="$model-send-failure:localhost")
    command = command_parser.parse(event.body)
    assert command is not None
    target = harness.ingress.deps.resolver.build_message_target(
        room_id=room.room_id,
        thread_id=None,
        reply_to_event_id=event.event_id,
        event_source=event.source,
    )

    async def fail_send(_request: SendTextRequest) -> None:
        return None

    with patch("mindroom.commands.handler.handle_model_command", return_value=("✅ Model changed", None)) as mutate:
        with (
            patch.object(harness.gateway, "send_text", new=fail_send),
            pytest.raises(RuntimeError, match="did not return a Matrix event ID"),
        ):
            await harness.dispatcher.deps.command_executor.execute(
                room,
                event,
                _SENDER,
                command,
                target=target,
                handled_turn=TurnRecord.create([event.event_id]),
                acts_for_requester=False,
            )

        pending_turn = await harness.turn_store.get_turn_record(event.event_id)
        assert pending_turn is not None
        assert pending_turn.command_execution_started
        assert pending_turn.command_result_text == "✅ Model changed"

        await harness.dispatcher.deps.command_executor.execute(
            room,
            event,
            _SENDER,
            command,
            target=target,
            handled_turn=pending_turn,
            acts_for_requester=False,
        )

    mutate.assert_called_once()
    assert harness.gateway.sent[0].response_text == "✅ Model changed"
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id)


@pytest.mark.asyncio
async def test_failed_mutating_command_execution_requires_manual_retry(config: Config, tmp_path: Path) -> None:
    """A failed admitted attempt must report uncertainty instead of rerunning automatically."""
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general")
    event = _text_event("!model default", event_id="$model-ambiguous:localhost")
    command = command_parser.parse(event.body)
    assert command is not None
    target = harness.ingress.deps.resolver.build_message_target(
        room_id=room.room_id,
        thread_id=None,
        reply_to_event_id=event.event_id,
        event_source=event.source,
    )
    with (
        patch(
            "mindroom.commands.handler.handle_model_command",
            side_effect=RuntimeError("transient failure"),
        ) as attempt,
        pytest.raises(RuntimeError, match="transient failure"),
    ):
        await harness.dispatcher.deps.command_executor.execute(
            room,
            event,
            _SENDER,
            command,
            target=target,
            handled_turn=TurnRecord.create([event.event_id]),
            acts_for_requester=False,
        )

    pending_turn = await harness.turn_store.get_turn_record(event.event_id)
    assert pending_turn is not None
    assert pending_turn.command_execution_started
    assert pending_turn.command_result_text is None

    with patch("mindroom.commands.handler.handle_model_command") as replay:
        await harness.dispatcher.deps.command_executor.execute(
            room,
            event,
            _SENDER,
            command,
            target=target,
            handled_turn=pending_turn,
            acts_for_requester=False,
        )

    attempt.assert_called_once()
    replay.assert_not_called()
    assert "outcome is uncertain" in harness.gateway.sent[0].response_text
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id)


@pytest.mark.asyncio
async def test_router_relay_replay_picks_nobody_new_past_its_own_unreadable_history(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replay that cannot read its own events since the message may have routed it: it waits and routes nobody."""
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general")
    event = _text_event("route this", event_id="$router-replay:localhost")
    handled_turn = TurnRecord.create([event.event_id], completed=False)

    async def route() -> ResponseAction | None:
        return await execute_router_relay(
            harness.dispatcher.deps,
            room,
            event,
            (),
            requester_user_id=_SENDER,
            restrictions=TurnRestrictions(),
            handled_turn=handled_turn,
        )

    # The first attempt stops after its send, before it records the route it sent.
    with (
        patch.object(harness.turn_store, "record_placeholder", side_effect=RuntimeError("stopped")),
        pytest.raises(RuntimeError, match="stopped"),
    ):
        await route()
    assert len(harness.gateway.routes) == 1
    unreadable = AsyncMock(side_effect=UnresolvedOpaqueRoomHistoryError("own ciphertext"))
    monkeypatch.setattr(harness.gateway, "sent_route", unreadable)

    assert await route() is None

    unreadable.assert_awaited_once()
    assert len(harness.gateway.routes) == 1
    # The turn stays pending, so a replay that can read the room again adopts the route or picks anew.
    record = await harness.turn_store.get_turn_record(event.event_id)
    assert record is not None
    assert record.completed is False
    assert harness.ignored_dispatch_sources == []


@pytest.mark.asyncio
async def test_router_relay_replay_adopts_durable_response(config: Config, tmp_path: Path) -> None:
    """A router replay must reuse the relay persisted before terminal settlement."""
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general")
    event = _text_event("route this", event_id="$router-replay:localhost")
    handled_turn = TurnRecord.create([event.event_id], completed=False)

    with patch.object(harness.turn_store, "record_responded_turn"):
        await execute_router_relay(
            harness.dispatcher.deps,
            room,
            event,
            (),
            requester_user_id=_SENDER,
            restrictions=TurnRestrictions(),
            handled_turn=handled_turn,
        )

    pending_turn = await harness.turn_store.get_turn_record(event.event_id)
    assert pending_turn is not None
    assert pending_turn.completed is False
    assert pending_turn.response_event_id == "$route-1:localhost"

    await execute_router_relay(
        harness.dispatcher.deps,
        room,
        event,
        (),
        requester_user_id=_SENDER,
        restrictions=TurnRestrictions(),
        handled_turn=handled_turn,
    )

    assert len(harness.gateway.routes) == 1
    record = await harness.turn_store.get_turn_record(event.event_id)
    assert record is not None
    assert record.completed is True
    assert record.response_event_id == "$route-1:localhost"
    # The adopted route ends the message's journal work, as the route's own send does.
    assert harness.ignored_dispatch_sources[-1] == (event.event_id,)


@pytest.mark.asyncio
async def test_command_dispatch_failure_propagates_without_recording_terminal_outcome(
    config: Config,
    tmp_path: Path,
) -> None:
    """A failed owner command must retain only retryable pending intent."""
    harness = _build_harness(config, tmp_path, agent_name="general")
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    event = _text_event("!help", event_id="$failed-command:localhost")

    with (
        patch("mindroom.command_turn_executor.handle_command", side_effect=RuntimeError("command failed")),
        pytest.raises(RuntimeError, match="command failed"),
    ):
        await harness.deliver(room, event)

    record = await harness.turn_store.get_turn_record(event.event_id)
    assert record is not None
    assert record.completed is False
    assert record.response_event_id is None


@pytest.mark.asyncio
async def test_agent_a_command_is_not_aimed_at_consumes_it_without_responding(config: Config, tmp_path: Path) -> None:
    """A bot stays silent on a command aimed at another: the candidate with the lowest Matrix ID runs this one."""
    harness = _build_harness(config, tmp_path, agent_name="research")
    room = _room_with_members(config, "general", "research")
    event = _text_event("!help", event_id="$command:localhost")

    await harness.deliver(room, event)

    assert harness.policy.plan_turn_calls == 0
    assert harness.runner.requests == []
    assert harness.gateway.sent == []
    # Commands are control inputs: even a silently consumed one never enters the gate.
    assert harness.gate_batches == []
    # Exact callback truth stays compact when only the router owns the visible reply.
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id) is False
    assert harness.ignored_dispatch_sources == [(event.event_id,)]


@pytest.mark.asyncio
async def test_normal_desktop_agent_owns_desktop_command(tmp_path: Path) -> None:
    """A requester can pair Desktop directly in a normal agent's private room."""
    config = bind_runtime_paths(
        Config(
            agents={
                "computer": AgentConfig(
                    display_name="Computer",
                    tools=["desktop"],
                ),
            },
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path, agent_name="computer")
    room = _room_with_members(config, "computer")
    room.members_synced = True
    event = _text_event("/desktop status", event_id="$desktop-command:localhost")

    await harness.deliver(room, event)

    assert harness.policy.plan_turn_calls == 0
    assert harness.runner.requests == []
    assert harness.gate_batches == []
    assert len(harness.gateway.sent) == 1
    assert "Desktop setup is required" in harness.gateway.sent[0].response_text
    assert DESKTOP_PAIRING_GUIDANCE in harness.gateway.sent[0].response_text
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id) is True


@pytest.mark.asyncio
async def test_same_turn_after_restart_produces_exactly_one_response(config: Config, tmp_path: Path) -> None:
    """Replaying one handled turn through fresh turn owners never responds twice.

    The second harness shares only the stored turn rows, simulating a process
    restart that re-delivers the same Matrix event. It opens its own database
    handle, so nothing is inherited in memory and the whole guard rests on the
    restarted store reading the rows the first run wrote.
    """
    room = _room_with_members(config, "general")
    event = _text_event("respond exactly once")

    first_run = _build_harness(config, tmp_path)
    await first_run.turn_store.warm()
    await first_run.deliver(room, event)
    assert len(first_run.runner.requests) == 1
    assert await first_run.turn_store.is_handled(_ROOM_ID, event.event_id) is True

    restarted_run = _build_harness(config, tmp_path)
    await restarted_run.turn_store.warm()
    await restarted_run.deliver(room, _text_event("respond exactly once"))

    assert restarted_run.runner.requests == []
    assert restarted_run.gateway.sent == []
    assert restarted_run.policy.plan_turn_calls == 0
    assert await restarted_run.turn_store.is_handled(_ROOM_ID, event.event_id) is True


@pytest.mark.asyncio
async def test_interactive_selection_acks_generates_and_records_once(config: Config, tmp_path: Path) -> None:
    """The interactive selection path acks, runs generation, and records the turn."""
    harness = _build_harness(config, tmp_path)
    room = nio.MatrixRoom(_ROOM_ID, _entity_user_id(config, "general"))
    selection = InteractiveSelection(
        question_event_id="$question:localhost",
        question_text="Which role should I use?",
        selection_key="🧭",
        selected_label="Department head",
        selected_value="department_head",
        thread_id="$thread-root:localhost",
    )

    await harness.selections._handle_interactive_selection(
        room,
        selection=selection,
        facts=_SELECTION_FACTS,
        source_event_id="$selection:localhost",
        response_target=harness.selections._interactive_selection_target(room.room_id, selection),
    )

    assert len(harness.gateway.sent) == 1
    ack_request = harness.gateway.sent[0]
    assert ack_request.response_text == "Thinking..."
    assert ack_request.target.resolved_thread_id == selection.thread_id
    assert ack_request.target.reply_to_event_id == selection.question_event_id
    assert ack_request.reply_write is not None
    assert ack_request.reply_write.span.delivery_id == "$selection:localhost"

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.prompt == interactive.build_selection_prompt(selection)
    assert request.existing_event_id == "$sent-1:localhost"
    assert request.response_envelope.target.reply_to_event_id == selection.question_event_id
    assert request.response_envelope.target.resolved_thread_id == selection.thread_id
    # The selection queued as a barrier, but its answer replies to a message.
    assert request.response_envelope.source_kind == MESSAGE_SOURCE_KIND
    assert request.sources == ResponseSources(
        pending_event_ids=("$selection:localhost",),
        logical_source_event_ids=("$selection:localhost",),
        discovery_event_ids=(selection.question_event_id,),
    )
    metadata = request.matrix_run_metadata
    assert metadata is not None
    assert metadata[run_metadata_keys.MATRIX_SOURCE_EVENT_IDS_METADATA_KEY] == ["$selection:localhost"]
    assert metadata[run_metadata_keys.MATRIX_TURN_DISCOVERY_EVENT_IDS_METADATA_KEY] == [selection.question_event_id]

    assert await harness.turn_store.is_handled(_ROOM_ID, selection.question_event_id) is True
    assert await harness.turn_store.is_handled(_ROOM_ID, "$selection:localhost") is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_interactive_selection_waits_for_reload_and_rechecks_authorization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A queued selection must not acknowledge or answer after its requester is revoked."""
    runtime_paths = test_runtime_paths(tmp_path / "runtime")
    old_config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General",
                    access=ResponderAccessConfig(users=[_SENDER]),
                ),
            },
        ),
        runtime_paths,
    )
    new_config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(
                    display_name="General",
                    access=ResponderAccessConfig(users=[]),
                ),
            },
        ),
        runtime_paths,
    )
    harness = _build_harness(old_config, tmp_path)
    room = nio.MatrixRoom(_ROOM_ID, _entity_user_id(old_config, "general"))
    selection = InteractiveSelection(
        question_event_id="$question:localhost",
        question_text="Which option should I use?",
        selection_key="1",
        selected_label="Option 1",
        selected_value="Option 1",
        thread_id="$thread-root:localhost",
    )
    source_event_id = "$selection-during-reload:localhost"
    admission_gate = harness.runtime.response_admission_gate
    assert admission_gate.close_if_idle()
    gate_wait_started = _observe_admission_wait(harness, monkeypatch)
    selection_task = asyncio.create_task(
        harness.selections._handle_interactive_selection(
            room,
            selection=selection,
            facts=_SELECTION_FACTS,
            source_event_id=source_event_id,
            response_target=harness.selections._interactive_selection_target(room.room_id, selection),
        ),
    )
    try:
        await asyncio.wait_for(gate_wait_started.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
        assert harness.gateway.sent == []
        harness.runtime.orchestrator.config = new_config
    except BaseException:
        admission_gate.reopen()
        await _cleanup_failed_task(selection_task)
        raise

    admission_gate.reopen()
    await asyncio.wait_for(selection_task, timeout=SETTLE_TIMEOUT_SECONDS)
    assert harness.gateway.sent == []
    assert harness.runner.requests == []
    assert harness.ignored_dispatch_sources == [(source_event_id,)]


@pytest.mark.asyncio
async def test_edited_question_selection_uses_its_exact_source_as_turn_identity(
    config: Config,
    tmp_path: Path,
) -> None:
    """Two prompt revisions at one Matrix target each receive their selected response."""
    harness = _build_harness(config, tmp_path)
    room = nio.MatrixRoom(_ROOM_ID, _entity_user_id(config, "general"))
    original = InteractiveSelection(
        question_event_id="$question:localhost",
        question_text="Original?",
        selection_key="1",
        selected_label="Original",
        selected_value="original",
        thread_id="$thread-root:localhost",
    )
    replacement = replace(
        original,
        question_text="Replacement?",
        selected_label="Replacement",
        selected_value="replacement",
    )

    await harness.selections._handle_interactive_selection(
        room,
        selection=original,
        facts=_SELECTION_FACTS,
        source_event_id="$original-selection:localhost",
        response_target=harness.selections._interactive_selection_target(room.room_id, original),
    )
    await harness.selections._handle_interactive_selection(
        room,
        selection=replacement,
        facts=_SELECTION_FACTS,
        source_event_id="$replacement-selection:localhost",
        response_target=harness.selections._interactive_selection_target(room.room_id, replacement),
    )

    assert len(harness.runner.requests) == 2
    assert len(harness.gateway.sent) == 2
    assert await harness.turn_store.is_handled(_ROOM_ID, "$original-selection:localhost") is True
    assert await harness.turn_store.is_handled(_ROOM_ID, "$replacement-selection:localhost") is True


@pytest.mark.asyncio
async def test_numeric_interactive_selection_defers_to_tool_approval_continuation(
    config: Config,
    tmp_path: Path,
) -> None:
    """A numeric answer stays journal-owned while its response waits for approval."""
    harness = _build_harness(config, tmp_path)
    harness.runner.answers = False
    selection = InteractiveSelection(
        question_event_id="$question:localhost",
        question_text="Which option should I use?",
        selection_key="1",
        selected_label="Option 1",
        selected_value="Option 1",
        thread_id="$thread-root:localhost",
    )
    harness.ingress.deps.interactive_questions.claim_interactive_text = AsyncMock(
        return_value=selection,
    )
    event = _text_event("1", event_id="$selection:localhost", thread_id=selection.thread_id)

    outcome = await harness.ingress.handle_text_event(
        _room_with_members(config, "general"),
        event,
    )
    # The queue and the runner-owned task own the answer, so a retry of its source is not refused as claimed.
    assert harness.turn_store.has_live_turn_claim(event.event_id) is False
    await harness.gate.drain_all()
    await harness.runner.settle_inbox_responses()

    assert outcome is TurnDispatchOutcome.DEFERRED
    assert len(harness.runner.requests) == 1
    assert await harness.turn_store.is_handled(_ROOM_ID, event.event_id) is False
    assert harness.ignored_dispatch_sources == []


@pytest.mark.asyncio
@pytest.mark.parametrize("already_answered", [False, True], ids=["open", "owner-finished"])
async def test_steward_does_not_route_another_bots_numeric_selection(
    tmp_path: Path,
    journal_store: EventJournalStore,
    *,
    already_answered: bool,
) -> None:
    """A two-agent thread's steward leaves a matching digit to the bot that asked the question."""
    config = _two_agent_config(tmp_path)
    room = _room_with_members(config, "general", "research")
    bot_a_id = _entity_user_id(config, "general")
    bot_b_id = _entity_user_id(config, "research")
    root = _text_event("Help me choose", event_id=_THREAD_ROOT)
    question = _text_event(
        "Which option?",
        sender=bot_a_id,
        event_id="$question:localhost",
        thread_id=_THREAD_ROOT,
    )
    prompt = InteractivePrompt("general", question.body, {"1": "one"}, {"1": "One"}, root.event_id)
    question.source["content"].update(interactive_prompt_content(prompt))
    history = thread_history_result(
        [
            make_visible_message(body=root.body, event_id=root.event_id),
            make_visible_message(sender=bot_a_id, body=question.body, event_id=question.event_id),
            make_visible_message(sender=bot_b_id, body="Both choices have tradeoffs", timestamp=1_000_001),
        ],
        is_full_history=True,
    )
    owner = _build_harness(config, tmp_path / "owner", agent_name="general", thread_history=history)
    steward = _build_harness(config, tmp_path / "steward", agent_name="research", thread_history=history)
    assert isinstance(steward.runtime.orchestrator, ReadyRuntime)
    steward.runtime.orchestrator.steward = "research"
    steward.runtime.orchestrator.journal_store = journal_store
    principal = journal_store.principal(journal_principal_id("general", bot_a_id))
    _replace_harness_deps(owner, interactive_questions=principal)
    _replace_harness_deps(
        steward,
        interactive_questions=journal_store.principal(journal_principal_id("research", bot_b_id)),
    )
    for event in (root, question):
        await principal.admit(
            _inbound_event(room.room_id, event, EventKind.MESSAGE, EventClass.CONTEXT_ONLY),
            _projected_event(room.room_id, event, EventKind.MESSAGE, self_sender=bot_a_id),
        )

    answer = _text_event("1", thread_id=_THREAD_ROOT, origin_server_ts=1_000_002)

    async def answer_on_owner() -> None:
        await principal.admit(_inbound_event(room.room_id, answer, EventKind.MESSAGE, EventClass.ACTIONABLE))
        await owner.deliver(room, answer)
        await principal.settle(answer.event_id)
        [request] = owner.runner.requests
        assert request.response_envelope.target.reply_to_event_id == question.event_id

    if already_answered:
        await answer_on_owner()
    await steward.deliver(room, answer)
    assert steward.policy.plan_turn_calls == 1
    assert steward.ignored_dispatch_sources == [(answer.event_id,)]
    assert steward.gateway.routes == []
    assert steward.runner.requests == []
    if not already_answered:
        await answer_on_owner()


async def _project_text_prompt(
    room: nio.MatrixRoom,
    principal: PrincipalStore,
    owner_id: str,
) -> None:
    """Project the same visible root and prompt from which the journal snapshots text selections."""
    root = _text_event("Help me choose", event_id=_THREAD_ROOT)
    question = _text_event("Which option?", sender=owner_id, event_id="$question", thread_id=_THREAD_ROOT)
    prompt = InteractivePrompt("general", question.body, {"1": "one"}, {"1": "One"}, root.event_id)
    question.source["content"].update(interactive_prompt_content(prompt))
    for event in (root, question):
        await principal.admit(
            _inbound_event(room.room_id, event, EventKind.MESSAGE, EventClass.CONTEXT_ONLY),
            _projected_event(room.room_id, event, EventKind.MESSAGE, self_sender=owner_id),
        )


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("capacity", ["own", "route-only", "denied"])
@pytest.mark.parametrize("action", ["answer", "command", "hook", "route", "queued-edit", "numeric", "not-ready"])
async def test_candidate_steward_authority_grid(  # noqa: C901, PLR0915 - one real ingress seam, seven input paths
    capacity: str,
    action: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    journal_store: EventJournalStore,
) -> None:
    """A steward routes and revises with routing access, but needs its own access for reply side effects."""
    own, routable = capacity == "own", capacity != "denied"
    config = bind_runtime_paths(
        Config(
            agents={
                name: AgentConfig(
                    display_name=name.title(),
                    access=ResponderAccessConfig(users=[_OWNER, _SENDER] if name != "general" or own else [_OWNER]),
                )
                for name in ("general", "research", "writer")
            },
            router=RouterConfig(
                access=ResponderAccessConfig(
                    current_room_members=False,
                    users=[_OWNER, _SENDER] if routable else [_OWNER],
                ),
            ),
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    owner_id = _entity_user_id(config, "general")
    room = _joined_room(config, "general", "research", "writer")
    event = _text_event(
        {"command": "!help", "not-ready": "!help", "numeric": "1"}.get(action, "who can help?"),
        thread_id=_THREAD_ROOT if action == "numeric" else None,
        origin_server_ts=1_000_002,
    )
    if action in {"answer", "command", "not-ready"}:
        event.source["content"]["m.mentions"] = {"user_ids": [owner_id]}
    harness = _build_harness(config, tmp_path / "incumbent")
    assert isinstance(harness.runtime.orchestrator, ReadyRuntime)
    harness.runtime.orchestrator.steward = "general"
    harness.runtime.orchestrator.journal_store = journal_store
    principal_id = journal_principal_id("general", owner_id)
    principal = journal_store.principal(principal_id)
    _replace_harness_deps(harness, interactive_questions=principal)
    hooks = AsyncMock(return_value=False)
    monkeypatch.setattr(harness.dispatcher.deps.ingress_hook_runner, "emit_message_received_hooks", hooks)
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("research")),
    )

    if action == "not-ready":
        monkeypatch.setattr(
            harness.ingress.deps.resolver,
            "coalescing_thread_id",
            AsyncMock(side_effect=ThreadMembershipLookupError),
        )
    if action == "numeric":
        await _project_text_prompt(room, principal, owner_id)
        await principal.admit(_inbound_event(room.room_id, event, EventKind.MESSAGE, EventClass.ACTIONABLE))
    if action == "queued-edit":
        monkeypatch.setattr(harness.ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
        await harness.ingress.handle_text_event(room, event)
        if routable:
            key = CoalescingKey(_ROOM_ID, None, RequesterCoalescingOwner(_SENDER))
            async with asyncio.timeout(5):
                while not harness.gate._queued_pending_events(key):  # noqa: ASYNC110
                    await asyncio.sleep(0.001)
        edit = _text_event("* revised", event_id="$edit", origin_server_ts=1_000_003)
        edit.source["content"] |= {
            "m.new_content": {"msgtype": "m.text", "body": "revised"},
            "m.relates_to": {"rel_type": "m.replace", "event_id": event.event_id},
        }
        await harness.deliver(room, edit)
    else:
        await harness.deliver(room, event)

    assert len(harness.runner.requests) == int(own and action in {"answer", "numeric"})
    assert len(harness.gateway.sent) == int(own and action in {"command", "not-ready", "numeric"})
    if action == "hook":
        assert hooks.await_count == int(own)
    expect_route = (routable and action in {"route", "hook", "queued-edit"}) or (
        capacity == "route-only" and action == "numeric"
    )
    assert len(harness.gateway.routes) == int(expect_route)
    if capacity == "denied":
        assert await harness.turn_store.is_handled(room.room_id, event.event_id)
    if action == "queued-edit" and routable:
        assert harness.gateway.routes[0]["body"] == "revised"
    if action != "numeric":
        return

    async def prompt_open() -> bool:
        return await journal_store.has_open_interactive_text_prompt(
            room_id=room.room_id,
            thread_id=_THREAD_ROOT,
            selection_key="1",
            source_event_id="$next-answer",
            eligible_principal_ids=(principal_id,),
        )

    assert await prompt_open() is not own
    if capacity != "route-only":
        return

    answer = _text_event(
        "1",
        sender=_OWNER,
        event_id="$eligible-answer",
        thread_id=_THREAD_ROOT,
        origin_server_ts=1_000_003,
    )
    await principal.admit(_inbound_event(room.room_id, answer, EventKind.MESSAGE, EventClass.ACTIONABLE))
    await harness.deliver(room, answer)
    [request] = harness.runner.requests
    assert request.response_envelope.target.reply_to_event_id == "$question"
    assert not await prompt_open()

    # Restart without the local turn record, and revoke only reply access. The durable consumption still bars routing.
    config.agents["general"].access = ResponderAccessConfig(users=[])
    replay = _build_harness(config, tmp_path / "replay")
    assert isinstance(replay.runtime.orchestrator, ReadyRuntime)
    replay.runtime.orchestrator.steward = "general"
    replay.runtime.orchestrator.journal_store = journal_store
    _replace_harness_deps(replay, interactive_questions=principal)
    assert not replay.policy.can_reply_to_sender_in_room(_OWNER, room.room_id)
    assert replay.policy.routes_for_sender_in_room(_OWNER, room.room_id)
    await replay.deliver(room, answer)
    assert replay.ignored_dispatch_sources == [(answer.event_id,)]
    assert not replay.gateway.routes
    assert not replay.gateway.sent
    assert not replay.runner.requests


@pytest.mark.asyncio
async def test_interactive_selection_replay_adopts_durable_ack(config: Config, tmp_path: Path) -> None:
    """A retry after visible delivery reuses the first acknowledgement's durable row."""
    harness = _build_harness(config, tmp_path)
    harness.runner.answers = False
    room = nio.MatrixRoom(_ROOM_ID, _entity_user_id(config, "general"))
    selection = InteractiveSelection(
        question_event_id="$question:localhost",
        question_text="Which option should I use?",
        selection_key="1",
        selected_label="Option 1",
        selected_value="Option 1",
        thread_id="$thread-root:localhost",
    )
    selection_event_id = "$selection:localhost"

    # The first attempt's reply owns the selection without answering it, so it stays for a retry.
    assert (
        await harness.selections._handle_interactive_selection(
            room,
            selection=selection,
            facts=_SELECTION_FACTS,
            source_event_id=selection_event_id,
            response_target=harness.selections._interactive_selection_target(room.room_id, selection),
        )
        is True
    )

    pending_turn = await harness.turn_store.get_turn_record(selection.question_event_id)
    assert pending_turn is not None
    assert pending_turn.completed is False

    harness.runner.answers = True
    await harness.selections._handle_interactive_selection(
        room,
        selection=selection,
        facts=_SELECTION_FACTS,
        source_event_id=selection_event_id,
        response_target=harness.selections._interactive_selection_target(room.room_id, selection),
    )

    # The retry sends the acknowledgement under the same delivery id, which the
    # outbox resolves to the row its first attempt recorded.
    assert [request.reply_write.span.delivery_id for request in harness.gateway.sent] == [
        selection_event_id,
        selection_event_id,
    ]
    assert [request.reply_write.span.sources.discovery_event_ids for request in harness.gateway.sent] == [
        (selection.question_event_id,),
        (selection.question_event_id,),
    ]
    assert [request.sources.discovery_event_ids for request in harness.runner.requests] == [
        (selection.question_event_id,),
        (selection.question_event_id,),
    ]
    assert await harness.turn_store.is_handled(_ROOM_ID, selection.question_event_id) is True


@pytest.mark.asyncio
async def test_interactive_selection_persistence_failure_prevents_ack_and_generation(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed pending-context write must escape before any visible or persisted response."""
    harness = _build_harness(config, tmp_path)
    room = nio.MatrixRoom(_ROOM_ID, _entity_user_id(config, "general"))
    selection = InteractiveSelection(
        question_event_id="$question:localhost",
        question_text="Which option should I use?",
        selection_key="1",
        selected_label="Option 1",
        selected_value="Option 1",
        thread_id="$thread-root:localhost",
    )
    real_write = TurnRecordStore.write

    async def fail_pending_write(
        records: TurnRecordStore,
        operation: object,
        *args: object,
        **kwargs: object,
    ) -> object:
        if _is_pending_write_for(operation, args, selection.question_event_id):
            msg = "pending context write failed"
            raise OSError(msg)
        return await real_write(records, operation, *args, **kwargs)

    monkeypatch.setattr(TurnRecordStore, "write", fail_pending_write)

    with pytest.raises(OSError, match="pending context write failed"):
        await harness.selections._handle_interactive_selection(
            room,
            selection=selection,
            facts=_SELECTION_FACTS,
            source_event_id="$selection:localhost",
            response_target=harness.selections._interactive_selection_target(room.room_id, selection),
        )

    assert harness.gateway.sent == []
    assert harness.runner.requests == []


@pytest.mark.asyncio
async def test_interactive_selection_claim_conflict_accepts_racing_terminal_turn(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A completed owner that wins the pending-record race is a clean terminal outcome."""
    harness = _build_harness(config, tmp_path)
    room = nio.MatrixRoom(_ROOM_ID, _entity_user_id(config, "general"))
    selection = InteractiveSelection(
        question_event_id="$question:localhost",
        question_text="Which option should I use?",
        selection_key="1",
        selected_label="Option 1",
        selected_value="Option 1",
        thread_id="$thread-root:localhost",
    )
    real_record_pending = harness.turn_store.record_pending_turn

    async def lose_claim_race(_turn_record: TurnRecord) -> None:
        monkeypatch.setattr(harness.turn_store, "record_pending_turn", real_record_pending)
        await harness.turn_store.record_turn(
            TurnRecord.create(
                ["$selection:localhost"],
                response_event_id="$racing-response:localhost",
            ),
            room_id=_ROOM_ID,
        )

    monkeypatch.setattr(harness.turn_store, "record_pending_turn", lose_claim_race)

    await harness.selections._handle_interactive_selection(
        room,
        selection=selection,
        facts=_SELECTION_FACTS,
        source_event_id="$selection:localhost",
        response_target=harness.selections._interactive_selection_target(room.room_id, selection),
    )

    assert harness.gateway.sent == []
    assert harness.runner.requests == []


@pytest.mark.asyncio
async def test_interactive_selection_replacement_refusal_uses_checkpoint_replay(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A replaced runtime must bubble refusal so its Matrix event is replayed."""
    harness = _build_harness(config, tmp_path)
    room = nio.MatrixRoom(_ROOM_ID, _entity_user_id(config, "general"))
    selection = InteractiveSelection(
        question_event_id="$question:localhost",
        question_text="Which option should I use?",
        selection_key="1",
        selected_label="Option 1",
        selected_value="Option 1",
        thread_id="$thread-root:localhost",
    )
    selection_event_id = "$selection:localhost"

    async def refuse(request: ResponseRequest) -> SourceFate:
        harness.runner.requests.append(request)
        raise ResponseAdmissionRefusedError

    monkeypatch.setattr(harness.runner, "generate_response", refuse)

    with pytest.raises(ResponseAdmissionRefusedError):
        await harness.selections._handle_interactive_selection(
            room,
            selection=selection,
            facts=_SELECTION_FACTS,
            source_event_id=selection_event_id,
            response_target=harness.selections._interactive_selection_target(room.room_id, selection),
        )

    # Only the durably tracked acknowledgement was sent. Refusal performs no
    # untimed Matrix settlement inside replacement shutdown.
    assert len(harness.gateway.sent) == 1
    assert harness.gateway.edited == []

    record = await harness.turn_store.get_turn_record(selection_event_id)
    assert record is not None
    assert record.completed is False


@pytest.mark.asyncio
async def test_interactive_selection_redacted_after_ack_is_suppressed_under_lock(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The selection must be pending before ack and recheck aliases at response startup."""
    harness = _build_harness(config, tmp_path)
    room = nio.MatrixRoom(_ROOM_ID, _entity_user_id(config, "general"))
    selection = InteractiveSelection(
        question_event_id="$question:localhost",
        question_text="Which option should I use?",
        selection_key="1",
        selected_label="Option 1",
        selected_value="Option 1",
        thread_id="$thread-root:localhost",
    )
    selection_event_id = "$selection:localhost"

    async def send_ack_then_redact(request: SendTextRequest) -> str:
        harness.gateway.sent.append(request)
        pending = await harness.turn_store.get_turn_record(selection_event_id)
        assert pending is not None
        assert pending.conversation_target is not None
        assert pending.history_scope is not None
        await _redact(harness, selection_event_id, room.room_id)
        return "$ack:localhost"

    monkeypatch.setattr(harness.gateway, "send_text", send_ack_then_redact)

    await harness.selections._handle_interactive_selection(
        room,
        selection=selection,
        facts=_SELECTION_FACTS,
        source_event_id=selection_event_id,
        response_target=harness.selections._interactive_selection_target(room.room_id, selection),
    )

    assert len(harness.runner.requests) == 1
    record = await harness.turn_store.get_turn_record(selection_event_id)
    assert record is not None
    assert await harness.turn_store.deleted_sources(record) == {selection_event_id}
    assert await harness.turn_store.is_handled(_ROOM_ID, selection_event_id) is True
    assert await harness.turn_store.is_handled(_ROOM_ID, selection.question_event_id) is False


@pytest.mark.asyncio
async def test_interactive_selection_dispatch_setup_failure_finalizes_ack(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure before the runner adopts the reply still terminates the processing acknowledgment."""
    harness = _build_harness(config, tmp_path)
    harness.gateway.replies_own_events = True

    def fail_prompt_build(_selection: InteractiveSelection) -> str:
        msg = "selection prompt failed"
        raise RuntimeError(msg)

    monkeypatch.setattr("mindroom.interactive.build_selection_prompt", fail_prompt_build)
    room = nio.MatrixRoom(_ROOM_ID, _entity_user_id(config, "general"))
    selection = InteractiveSelection(
        question_event_id="$question:localhost",
        question_text="Process the attached report?",
        selection_key="1",
        selected_label="Yes",
        selected_value="Yes",
        thread_id="$thread-root:localhost",
    )

    await harness.selections._handle_interactive_selection(
        room,
        selection=selection,
        facts=_SELECTION_FACTS,
        source_event_id="$selection:localhost",
        response_target=harness.selections._interactive_selection_target(room.room_id, selection),
    )

    assert harness.runner.requests == []
    assert len(harness.gateway.sent) == 1
    assert harness.gateway.failed_dispatches == [("$sent-1:localhost", "⚠️ selection prompt failed")]
    assert await harness.turn_store.is_handled(_ROOM_ID, selection.question_event_id) is True
    assert await harness.turn_store.is_handled(_ROOM_ID, "$selection:localhost") is True


@pytest.mark.asyncio
async def test_interactive_selection_without_response_stays_retryable(config: Config, tmp_path: Path) -> None:
    """A selection whose generation yields no visible response must not be marked handled."""
    harness = _build_harness(config, tmp_path)
    harness.runner.answers = False
    room = nio.MatrixRoom(_ROOM_ID, _entity_user_id(config, "general"))
    selection = InteractiveSelection(
        question_event_id="$question:localhost",
        question_text="Which option should I use?",
        selection_key="2",
        selected_label="Option 2",
        selected_value="Option 2",
        thread_id="$thread-root:localhost",
    )

    # The reply's records own the selection, so its handler leaves it unsettled for a retry.
    assert (
        await harness.selections._handle_interactive_selection(
            room,
            selection=selection,
            facts=_SELECTION_FACTS,
            source_event_id="$selection:localhost",
            response_target=harness.selections._interactive_selection_target(room.room_id, selection),
        )
        is True
    )

    assert len(harness.runner.requests) == 1
    assert await harness.turn_store.is_handled(_ROOM_ID, selection.question_event_id) is False
    assert await harness.turn_store.is_handled(_ROOM_ID, "$selection:localhost") is False


@pytest.mark.asyncio
async def test_interactive_selection_interruption_records_handled_selection(
    config: Config,
    tmp_path: Path,
) -> None:
    """A selection its reply recorded answered stays handled when the interruption rethrows."""
    harness = _build_harness(config, tmp_path)
    harness.runner.deferred_sync_restart_error = asyncio.CancelledError("sync_restart")
    room = nio.MatrixRoom(_ROOM_ID, _entity_user_id(config, "general"))
    selection = InteractiveSelection(
        question_event_id="$question:localhost",
        question_text="Which option should I use?",
        selection_key="2",
        selected_label="Option 2",
        selected_value="Option 2",
        thread_id="$thread-root:localhost",
    )
    selection_event_id = "$selection:localhost"

    with pytest.raises(asyncio.CancelledError, match="sync_restart"):
        await harness.selections._handle_interactive_selection(
            room,
            selection=selection,
            facts=_SELECTION_FACTS,
            source_event_id=selection_event_id,
            response_target=harness.selections._interactive_selection_target(room.room_id, selection),
        )

    record = await harness.turn_store.get_turn_record(selection_event_id)
    assert record is not None
    assert record.completed is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize(("recover_as_member", "cold"), [(True, False), (False, False), (True, True)])
async def test_pending_membership_preserves_receipt_order_and_quiet_retry(  # noqa: PLR0915
    tmp_path: Path,
    recover_as_member: bool,
    cold: bool,
) -> None:
    """The exact admitted lane survives uncertainty, quiet retries, and a new dispatcher."""
    config = _membership_single_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    client = make_matrix_client_mock(user_id=_entity_user_id(config, "general"))
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[room.room_id])
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember(_SENDER, None, None)],
        room_id=room.room_id,
    )
    memberships = harness.runtime.agent_reply_memberships
    await refresh_memberships(memberships, config, runtime_paths_for(config), client)
    memberships.invalidate(config, reason="uncertain_sync_response")
    tracking_path = tmp_path / "dispatch-tracking"
    dispatcher = _obligation_runner(
        harness,
        tracking_path=tracking_path,
        matrix_user_id=_entity_user_id(config, "general"),
        entity_name="general",
        room=room,
    )
    attempted: list[str] = []
    failed = asyncio.Event()
    finished = asyncio.Event()
    real_callback = dispatcher.callbacks.on_message

    async def observe(room: nio.MatrixRoom, event: nio.RoomMessageFormatted) -> TurnDispatchOutcome:
        attempted.append(event.event_id)
        try:
            outcome = await real_callback(room, event)
        except ReplyMembershipPendingError:
            failed.set()
            raise
        if event.event_id == "$second":
            finished.set()
        return outcome

    dispatcher.callbacks = replace(dispatcher.callbacks, on_message=observe)
    first = _text_event("first owed", event_id="$first")
    second = _text_event("second owed", event_id="$second")
    for event in (first, second):
        await admit_dispatch_event(dispatcher, room, event, EventKind.MESSAGE, EventClass.ACTIONABLE)
    dispatcher.release_turn_replay()
    dispatcher.start()
    try:
        await asyncio.wait_for(failed.wait(), timeout=4)  # above the first gate's 1 s wait for the router
        assert attempted == ["$first"]
        assert await dispatcher.store.is_pending("$first")
        assert await dispatcher.store.is_pending("$second")
        assert await harness.turn_store.get_turn_record("$first") is None
        assert harness.runner.requests == []
        if cold:
            await dispatcher.stop()
            dispatcher = _obligation_runner(
                harness,
                tracking_path=tracking_path,
                matrix_user_id=_entity_user_id(config, "general"),
                entity_name="general",
                room=room,
            )
            dispatcher.callbacks = replace(dispatcher.callbacks, on_message=observe)
        client.joined_members.return_value = nio.JoinedMembersResponse(
            members=[nio.RoomMember(_SENDER, None, None)] if recover_as_member else [],
            room_id=room.room_id,
        )
        await refresh_memberships(memberships, config, runtime_paths_for(config), client)
        if not recover_as_member:
            room.remove_member(_SENDER)  # This bot's own sync sees the departure too.
        if cold:
            dispatcher.release_turn_replay()
            dispatcher.start()
        # No admission or wake: the worker's existing failed-lane timer owns recovery.
        await asyncio.wait_for(finished.wait(), timeout=4)
        await harness.gate.drain_all()
        await harness.runner.settle_inbox_responses()
        assert attempted == ["$first", "$first", "$second"]
        await _settle_dispatcher(harness, dispatcher)
    finally:
        await dispatcher.stop()
    # Each top-level message is its own conversation, so the two answers may start in either order once dispatched
    # in receipt order.
    assert sorted(request.prompt for request in harness.runner.requests) == (
        ["first owed", "second owed"] if recover_as_member else []
    )
    assert await harness.turn_store.is_handled(_ROOM_ID, "$first")
    assert await harness.turn_store.is_handled(_ROOM_ID, "$second")
    assert not await dispatcher.store.is_pending("$first")
    assert not await dispatcher.store.is_pending("$second")


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("race", ["stable", "pending", "denied", "explicit_grant"])
async def test_late_membership_change_preserves_exact_source(  # noqa: PLR0915
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    race: str,
) -> None:
    """Late uncertainty retains the admitted obligation; real denial still settles it."""
    config = _membership_single_agent_config(tmp_path)
    if race == "explicit_grant":
        config.agents["general"].access.users = [_SENDER]
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event(
        f"{_entity_user_id(config, 'general')} answer once",
        event_id="$late-membership:localhost",
    )
    client = make_matrix_client_mock(user_id=_entity_user_id(config, "general"))
    client.joined_rooms.return_value = nio.JoinedRoomsResponse(rooms=[room.room_id])
    client.joined_members.return_value = nio.JoinedMembersResponse(
        members=[nio.RoomMember(_SENDER, None, None)],
        room_id=room.room_id,
    )
    memberships = harness.runtime.agent_reply_memberships
    await refresh_memberships(memberships, config, runtime_paths_for(config), client)
    dispatcher = _obligation_runner(
        harness,
        tracking_path=tmp_path / "dispatch-tracking",
        matrix_user_id=_entity_user_id(config, "general"),
        entity_name="general",
        room=room,
    )
    visible = harness.dispatcher.deps.visible_responses
    # Replace recording-only settlement seam with actual production journal owner.
    visible.deps = replace(
        visible.deps,
        settle_ignored_sources=dispatcher.settle_intentionally_ignored_turn_sources,
    )
    _replace_harness_deps(
        harness,
        dispatch_source_is_terminal=dispatcher.source_is_terminal,
    )
    reached, release = asyncio.Event(), asyncio.Event()
    first = True
    plan_turn = TurnPolicy.plan_turn

    async def hold_after_strict_authorization(policy: TurnPolicy, *args: object, **kwargs: object) -> object:
        nonlocal first
        if first:
            first = False
            assert harness.policy.can_reply_to_sender_in_room(_SENDER, room.room_id)
            reached.set()
            await release.wait()
        return await plan_turn(policy, *args, **kwargs)

    monkeypatch.setattr(TurnPolicy, "plan_turn", hold_after_strict_authorization)
    await admit_dispatch_event(dispatcher, room, event, EventKind.MESSAGE, EventClass.ACTIONABLE)
    try:
        await dispatcher.drain_once()
        await asyncio.wait_for(reached.wait(), timeout=3)
        if race in {"pending", "explicit_grant"}:
            memberships.invalidate(config, reason="uncertain_sync_response")
            if race == "pending":
                with pytest.raises(ReplyMembershipPendingError):
                    harness.policy.can_reply_to_sender_in_room(_SENDER, room.room_id)
            else:
                assert harness.policy.can_reply_to_sender_in_room(_SENDER, room.room_id)
        elif race == "denied":
            client.joined_members.return_value = nio.JoinedMembersResponse(members=[], room_id=room.room_id)
            await refresh_memberships(memberships, config, runtime_paths_for(config), client)
            assert not harness.policy.can_reply_to_sender_in_room(_SENDER, room.room_id)
        release.set()
        await harness.gate.drain_all()
        await harness.runner.settle_inbox_responses()
        before = {
            "pending": await dispatcher.store.is_pending(event.event_id),
            "response_count": len(harness.runner.requests),
            "ledger_exists": await harness.turn_store.get_turn_record(event.event_id) is not None,
            "retry_requests": list(harness.retried_dispatch_sources),
        }
        if race == "pending":
            assert before["pending"] is True
            assert before["response_count"] == 0
            assert before["ledger_exists"] is False
            assert before["retry_requests"] == [(event.event_id,)]
            await refresh_memberships(memberships, config, runtime_paths_for(config), client)
        await _settle_dispatcher(harness, dispatcher)
        after_count = len(harness.runner.requests)
        await dispatcher.drain_once()
        await harness.gate.drain_all()
        await harness.runner.settle_inbox_responses()
        assert len(harness.runner.requests) == after_count
        if race == "pending":
            assert (before["pending"], before["response_count"], after_count) == (True, 0, 1), (
                "Accepted source must remain pending through uncertainty, then answer exactly once after refresh",
                before,
                after_count,
            )
        elif race == "denied":
            assert (before["pending"], before["response_count"], after_count) == (False, 0, 0)
        else:
            assert (before["response_count"], after_count) == (1, 1)
    finally:
        release.set()
        await dispatcher.stop()
        await harness.gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("case", ["self", "other-agent", "team", "human", "sidecar", "denied", "not-joined"])
async def test_adaptive_debounce_rejects_ineligible_text_before_history(
    config: Config,
    tmp_path: Path,
    case: str,
) -> None:
    """Targeted text and ineligible responders never need a history read just to choose a delay."""
    config.agents["general"].participation = ParticipationConfig(debounce_seconds=1)
    with_responder_access(config, "general", users=["@other:localhost" if case == "denied" else _SENDER])
    if case == "team":
        config.agents["writer"] = AgentConfig(display_name="Writer")
        for name in ("research", "writer"):
            with_responder_access(config, name, users=[_SENDER])
        persist_entity_accounts(config, runtime_paths_for(config))
    harness = _build_harness(config, tmp_path)
    # Two reachable off-room mentions count as a team request even though neither is a live room mention.
    members = ("research",) if case == "not-joined" else ("general",) if case == "team" else ("general", "research")
    room = _room_with_members(config, *members)
    room.members_synced = True
    room.add_member("@other:localhost", "Other", None)
    event = _text_event("follow-up", thread_id=_THREAD_ROOT)
    match case:
        case "self" | "sidecar":
            mentions = [_entity_user_id(config, "general")]
        case "other-agent":
            mentions = [_entity_user_id(config, "research")]
        case "team":
            mentions = [_entity_user_id(config, name) for name in ("research", "writer")]
        case "human":
            mentions = ["@other:localhost"]
        case _:
            mentions = []
    content = event.source["content"] | {"m.mentions": {"user_ids": mentions}}
    client = harness.ingress._client()
    if case == "sidecar":
        content["body"] = "Details. " * 9_000
        content, payload = await _route_with_file(content)
        content.pop("m.mentions")  # Only the canonical downloaded content contains the mention.
        client.download = AsyncMock(return_value=MagicMock(spec=nio.DownloadResponse, body=payload))
    prepared = PreparedIngress(event.sender, event.event_id, event.body, event.source | {"content": content})
    resolver = harness.ingress.deps.resolver
    claims = AsyncMock()
    resolver.deps = replace(resolver.deps, claimed_command_events=claims)

    seconds = await harness.ingress._adaptive_text_debounce_seconds(
        prepared,
        room,
        facts=make_ingress_facts(_SENDER),
        key=requester_coalescing_key(room.room_id, _THREAD_ROOT, _SENDER),
    )

    assert seconds == 0
    resolver.deps.conversation_reader.read.assert_not_awaited()
    resolver.deps.conversation_reader.read_strict.assert_not_awaited()
    claims.assert_not_awaited()
    client.room_get_state.assert_not_awaited()
    if case == "sidecar":
        client.download.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("marker", "expected_seconds"),
    [(None, 1.0), ({"id": ""}, 1.0), ({"id": "upload", "more": True}, 0.0), ({"id": "upload", "more": False}, 0.0)],
    ids=["unmarked", "malformed", "open", "final"],
)
async def test_adaptive_debounce_skips_context_for_valid_submission_markers(
    config: Config,
    tmp_path: Path,
    marker: object,
    expected_seconds: float,
) -> None:
    """Composer submissions use their own wait, even in a thread eligible for adaptive participation."""
    config.agents["general"].participation = ParticipationConfig(debounce_seconds=1)
    history = thread_history_result(
        [
            make_visible_message(sender="@other:localhost", body="earlier", event_id=_THREAD_ROOT),
            make_visible_message(sender=_entity_user_id(config, "general"), body="answer", event_id="$answer"),
        ],
        is_full_history=True,
    )
    harness = _build_harness(config, tmp_path, thread_history=history)
    room = _room_with_members(config, "general", "research")
    room.add_member("@other:localhost", "Other", None)
    event = _text_event("follow-up", thread_id=_THREAD_ROOT)
    if marker is not None:
        event.source["content"][constants.SUBMISSION_CONTENT_KEY] = marker
    prepared = PreparedIngress(event.sender, event.event_id, event.body, event.source)
    resolver = harness.ingress.deps.resolver
    with (
        patch.object(resolver, "extract_mention_context", wraps=resolver.extract_mention_context) as mentions,
        patch.object(resolver, "extract_dispatch_context", wraps=resolver.extract_dispatch_context) as dispatch,
    ):
        seconds = await harness.ingress._adaptive_text_debounce_seconds(
            prepared,
            room,
            facts=make_ingress_facts(_SENDER),
            key=requester_coalescing_key(room.room_id, _THREAD_ROOT, _SENDER),
        )

    assert seconds == expected_seconds
    if expected_seconds:
        mentions.assert_awaited()
        dispatch.assert_awaited_once()
    else:
        mentions.assert_not_awaited()
        dispatch.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("local_unread", "claimed"), [(False, False), (True, False), (False, True)])
async def test_adaptive_debounce_uses_only_local_fork_participation(
    config: Config,
    tmp_path: Path,
    *,
    local_unread: bool,
    claimed: bool,
) -> None:
    """Same-room ancestors count even for departed humans, unless their event was a claimed command."""
    config.agents["general"].participation = ParticipationConfig(debounce_seconds=1)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")
    fork = make_visible_message(
        event_id=_THREAD_ROOT,
        sender=_SENDER,
        content={constants.FORK_CONTENT_KEY: {"thread_id": "$parent", "event_id": "$answer"}},
    )
    parent = make_visible_message(
        event_id="$parent",
        sender="@departed:localhost",
        body="earlier thought",
        content={
            constants.FORK_CONTENT_KEY: {
                "room_id": "!foreign:localhost",
                "thread_id": "$foreign",
                "event_id": "$foreign",
            },
        },
    )
    answer = make_visible_message(event_id="$answer", sender=_entity_user_id(config, "general"), body="earlier answer")
    pages = {
        _THREAD_ROOT: _conversation_page([fork]),
        "$parent": _conversation_page([parent, answer]),
    }
    parent_page = pages["$parent"]
    pages["$parent"] = replace(
        parent_page,
        messages=tuple(replace(message, thread_id="$parent") for message in parent_page.messages),
    )
    resolver = harness.ingress.deps.resolver
    reader = resolver.deps.conversation_reader
    reader.may_have_unread_history.return_value = local_unread
    reader.read.side_effect = reader.read_strict.side_effect = lambda *, thread_id, **_: pages[thread_id]
    claims = AsyncMock(return_value=frozenset({"$parent"}) if claimed else frozenset())
    resolver.deps = replace(resolver.deps, claimed_command_events=claims)
    event = _text_event("follow-up", thread_id=_THREAD_ROOT)
    prepared = PreparedIngress(event.sender, event.event_id, event.body, event.source)

    with patch("mindroom.conversation_resolver.authorize_cross_room_fork_access", new_callable=AsyncMock) as authorize:
        seconds = await harness.ingress._adaptive_text_debounce_seconds(
            prepared,
            room,
            facts=make_ingress_facts(_SENDER),
            key=requester_coalescing_key(room.room_id, _THREAD_ROOT, _SENDER),
        )

    assert seconds == (0 if claimed else 1)
    assert [call.kwargs["thread_id"] for call in reader.read_strict.await_args_list] == (
        [_THREAD_ROOT, "$parent"] if local_unread else []
    )
    claims.assert_awaited_once_with(room.room_id, ("$parent", "$answer", _THREAD_ROOT))
    authorize.assert_not_awaited()
    harness.ingress._client().room_get_state.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("mention", [False, True])
async def test_adaptive_text_admission_delays_then_passes_participation(
    config: Config,
    tmp_path: Path,
    mention: bool,
) -> None:
    """Agent participation delays ad hoc room text and follows it through response admission."""
    config.agents["general"].rooms = []
    config.rooms = {}
    config.defaults.participation = ParticipationConfig(
        debounce_seconds=30.0,
        decline_reaction="👍",
    )
    history = thread_history_result(
        [
            make_visible_message(sender="@other:localhost", body="earlier", event_id=_THREAD_ROOT),
            make_visible_message(sender=_entity_user_id(config, "general"), body="answer", event_id="$answer"),
        ],
        is_full_history=True,
    )
    harness = _build_harness(config, tmp_path, thread_history=history)
    room = _room_with_members(config, "general", "research")
    room.add_member("@other:localhost", "Other", None)
    await harness.ingress.handle_text_event(room, _text_event("my thought", thread_id=_THREAD_ROOT))
    key = requester_coalescing_key(room.room_id, _THREAD_ROOT, _SENDER)
    async with asyncio.timeout(5):
        while not (pending := harness.gate._queued_pending_events(key)):  # noqa: ASYNC110
            await asyncio.sleep(0)
    assert [event.text_debounce_seconds for event in pending] == [30.0]
    assert harness.runner.requests == []
    if mention:
        explicit = _text_event("please answer", event_id="$mention:localhost", thread_id=_THREAD_ROOT)
        explicit.source["content"]["m.mentions"] = {"user_ids": [_entity_user_id(config, "general")]}
        await harness.ingress.handle_text_event(room, explicit)
    else:
        await harness.gate.drain_all()
    await asyncio.wait_for(harness.runner.response_started.wait(), timeout=5)
    await harness.runner.settle_inbox_responses()
    assert len(harness.runner.requests) == 1
    if mention:
        assert harness.runner.requests[0].participation is None
        assert "my thought" in harness.runner.requests[0].prompt
    else:
        assert harness.runner.requests[0].participation == config.defaults.participation
        assert harness.runner.requests[0].participation.decline_reaction == "👍"
    await harness.gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["multi_human", "single_human", "mentioned"])
async def test_opted_in_active_backlog_preserves_idle_dispatch_and_requesters(
    config: Config,
    tmp_path: Path,
    mode: str,
) -> None:
    """Active backlogs dispatch one ordered turn per requester, selecting participation for multi-human context."""
    config.agents["general"].participation = ParticipationConfig(debounce_seconds=30)
    first_sender = _SENDER if mode == "single_human" else "@other:localhost"
    expected_batch_count = 1 if mode == "single_human" else 2
    history = thread_history_result(
        [
            make_visible_message(sender=first_sender, body="earlier", event_id=_THREAD_ROOT),
            make_visible_message(sender=_entity_user_id(config, "general"), body="working", event_id="$working"),
        ],
        is_full_history=True,
    )
    harness = _build_harness(config, tmp_path, thread_history=history)
    room = _room_with_members(config, "general", "research")
    room.add_member(first_sender, first_sender, None)
    idle = asyncio.Event()
    dispatched = asyncio.Event()
    batches: list[PreparedTurn] = []
    key = active_follow_up_coalescing_key(_ROOM_ID, _THREAD_ROOT)

    async def wait_until_idle(_room_id: str, _thread_id: str | None) -> None:
        await idle.wait()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)
        await harness.dispatcher.handle_prepared_turn(batch)
        await harness.runner.settle_inbox_responses()
        if len(batches) == expected_batch_count:
            dispatched.set()

    # The idle backlog must dispatch before the synthetic debounce can expire.
    debounce_seconds = 60.0
    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: debounce_seconds,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_until_idle,
    )
    try:
        for event_id, sender, body in (
            ("$first:localhost", first_sender, "first follow-up"),
            ("$second:localhost", _SENDER, "extra context"),
        ):
            event = _text_event(body, event_id=event_id, thread_id=_THREAD_ROOT, sender=sender)
            if mode == "mentioned" and event_id == "$second:localhost":
                event.source["content"]["m.mentions"] = {"user_ids": [_entity_user_id(config, "general")]}
            pending = make_pending_event(
                event,
                room,
                source_kind=MESSAGE_SOURCE_KIND,
                requester_user_id=sender,
                active_follow_up=True,
            )
            pending.text_debounce_seconds = debounce_seconds if mode == "multi_human" else 0.0
            await gate.admit(key, ready_result=ReadyPendingEvent(pending_event=pending))
        await asyncio.sleep(0)
        assert batches == []
        assert harness.runner.requests == []
        idle.set()
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await dispatched.wait()
        assert len(batches) == len(harness.runner.requests) == expected_batch_count
        assert all(batch.coalescing_key == key for batch in batches)
        if mode == "single_human":
            expected_turns = [(("$first:localhost", "$second:localhost"), _SENDER, (True, True), False)]
        else:
            expected_turns = [
                (("$first:localhost",), first_sender, (True, False), False),
                (("$second:localhost",), _SENDER, (False, True), mode == "multi_human"),
            ]
        assert [
            (
                batch.handled_turn.source_event_ids,
                request.user_id,
                ("first follow-up" in request.prompt, "extra context" in request.prompt),
                request.participation is not None,
            )
            for batch, request in zip(batches, harness.runner.requests, strict=True)
        ] == expected_turns
        assert [batch.facts.run_requester_id for batch in batches] == [
            requester for _, requester, _, _ in expected_turns
        ]
    finally:
        idle.set()
        await gate.drain_all()


async def _wraps_up_after_tool_batch(queue: _Conversation) -> bool:
    """Run the judgment a reply makes over ``queue`` after a tool batch, and return whether the reply wraps up."""
    notice = "WRAP UP"
    messages = [
        Message(role="user", content="Write the long report"),
        Message(
            role="assistant",
            tool_calls=[{"id": "call", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        ),
        Message(role="tool", content="result", tool_call_id="call", tool_name="read_file"),
    ]
    with queued_message_signal_context(queue, mid_turn_gate=queue.mid_turn_gate):
        await queued_notice_after_tool_batch(notice)(messages, ())
    return any(message.content == notice for message in messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("judgment", ["cannot_wait", "can_wait", "skipped", "no_mid_turn"])
@pytest.mark.parametrize("sender", [_SENDER, "@other:localhost"], ids=["requester", "another-person"])
async def test_a_message_the_running_reply_stopped_for_is_answered_without_participation(
    config: Config,
    tmp_path: Path,
    judgment: str,
    sender: str,
) -> None:
    """A queued message the mid-turn judge said the running reply cannot wait for is answered when the reply ends.

    Whoever sent it, the follow-up skips participation. A message the judge let wait, a wrap-up without a verdict,
    and an agent without mid_turn leave the follow-up to participation.
    """
    config.agents["general"].participation = ParticipationConfig(debounce_seconds=30)
    history = thread_history_result(
        [
            make_visible_message(sender="@other:localhost", body="earlier", event_id=_THREAD_ROOT),
            make_visible_message(sender=_SENDER, body="Write the long report", event_id="$task:localhost"),
            make_visible_message(sender=_entity_user_id(config, "general"), body="working", event_id="$working"),
        ],
        is_full_history=True,
    )
    harness = _build_harness(config, tmp_path, thread_history=history)
    room = _room_with_members(config, "general", "research")
    room.add_member("@other:localhost", "Other", None)
    event_id = "$correction:localhost"
    queue = _Conversation()
    if judgment != "no_mid_turn":

        async def evaluate(_request: JudgmentRequest) -> bool | None:
            return judgment == "can_wait"

        queue.mid_turn_gate = MidTurnGate(
            active_text="Write the long report",
            evaluate=evaluate,
            requester_id=_SENDER,
            on_stop=queue.mark_stopped_reply,
        )
    # Without text the message cannot be judged, so the reply wraps up without a verdict.
    text = None if judgment == "skipped" else "Stop, write the short summary instead"
    queue.add_waiting_human_message(event_id, text=text, requester_id=sender, mentions_nobody=True)
    # Unjudged, another person's untagged message lets the reply continue instead.
    wraps_up = judgment in {"cannot_wait", "no_mid_turn"} or (judgment == "skipped" and sender == _SENDER)
    assert await _wraps_up_after_tool_batch(queue) is wraps_up
    queue.mid_turn_gate = None
    idle = asyncio.Event()
    dispatched = asyncio.Event()

    async def wait_until_idle(_room_id: str, _thread_id: str | None) -> None:
        await idle.wait()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        await harness.dispatcher.handle_prepared_turn(batch)
        await harness.runner.settle_inbox_responses()
        dispatched.set()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_until_idle,
    )
    try:
        pending = make_pending_event(
            _text_event(
                "Stop, write the short summary instead",
                event_id=event_id,
                thread_id=_THREAD_ROOT,
                sender=sender,
            ),
            room,
            source_kind=MESSAGE_SOURCE_KIND,
            requester_user_id=sender,
            active_follow_up=True,
            notice=QueuedHumanNoticeReservation(queue, event_id),
        )
        await gate.admit(
            active_follow_up_coalescing_key(_ROOM_ID, _THREAD_ROOT),
            ready_result=ReadyPendingEvent(pending_event=pending),
        )
        idle.set()
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await dispatched.wait()
        (request,) = harness.runner.requests
        assert (request.participation is None) is (judgment == "cannot_wait")
        assert not queue.has_pending_human_messages()
    finally:
        idle.set()
        await gate.drain_all()


@pytest.mark.asyncio
async def test_a_correction_queued_behind_a_remark_that_waited_is_still_answered(
    config: Config,
    tmp_path: Path,
) -> None:
    """Another person's remark the judge let wait, then the requester's correction that stopped the reply.

    The follow-ups split by requester: the remark goes through participation, and the correction, whose notice the
    remark's turn released, is answered without it.
    """
    config.agents["general"].participation = ParticipationConfig(debounce_seconds=30)
    history = thread_history_result(
        [
            make_visible_message(sender="@other:localhost", body="earlier", event_id=_THREAD_ROOT),
            make_visible_message(sender=_SENDER, body="Write the long report", event_id="$task:localhost"),
            make_visible_message(sender=_entity_user_id(config, "general"), body="working", event_id="$working"),
        ],
        is_full_history=True,
    )
    harness = _build_harness(config, tmp_path, thread_history=history)
    room = _room_with_members(config, "general", "research")
    room.add_member("@other:localhost", "Other", None)
    verdicts = [True, False]

    async def evaluate(_request: JudgmentRequest) -> bool | None:
        return verdicts.pop(0)

    queue = _Conversation()
    queue.mid_turn_gate = MidTurnGate(
        active_text="Write the long report",
        evaluate=evaluate,
        requester_id=_SENDER,
        on_stop=queue.mark_stopped_reply,
    )
    messages = (
        ("$remark:localhost", "@other:localhost", "Nice weather today"),
        ("$correction:localhost", _SENDER, "Stop, write the short summary instead"),
    )
    for index, (event_id, sender, body) in enumerate(messages):
        queue.add_waiting_human_message(event_id, text=body, requester_id=sender, mentions_nobody=True)
        assert await _wraps_up_after_tool_batch(queue) is (index == 1)
    queue.mid_turn_gate = None
    idle = asyncio.Event()
    batches: list[PreparedTurn] = []
    dispatched = asyncio.Event()

    async def wait_until_idle(_room_id: str, _thread_id: str | None) -> None:
        await idle.wait()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)
        await harness.dispatcher.handle_prepared_turn(batch)
        await harness.runner.settle_inbox_responses()
        if len(batches) == len(messages):
            dispatched.set()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_until_idle,
    )
    try:
        for event_id, sender, body in messages:
            pending = make_pending_event(
                _text_event(body, event_id=event_id, thread_id=_THREAD_ROOT, sender=sender),
                room,
                source_kind=MESSAGE_SOURCE_KIND,
                requester_user_id=sender,
                active_follow_up=True,
                notice=QueuedHumanNoticeReservation(queue, event_id),
            )
            await gate.admit(
                active_follow_up_coalescing_key(_ROOM_ID, _THREAD_ROOT),
                ready_result=ReadyPendingEvent(pending_event=pending),
            )
        idle.set()
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await dispatched.wait()
        assert [
            (batch.handled_turn.source_event_ids, request.participation is None)
            for batch, request in zip(batches, harness.runner.requests, strict=True)
        ] == [(("$remark:localhost",), False), (("$correction:localhost",), True)]
    finally:
        idle.set()
        await gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("by_agent", [False, True], ids=["person", "agent"])
async def test_an_edit_before_the_turn_starts_changes_what_it_answers_unless_an_agent_made_it(
    config: Config,
    tmp_path: Path,
    by_agent: bool,
) -> None:
    """A person's message edited while it still waits is answered as edited, and an agent's as it was queued.

    Neither edit regenerates anything.
    """
    harness = _build_harness(config, tmp_path)
    regenerator = _NoEditRegeneration()
    _replace_harness_deps(harness, edit_regenerator=regenerator)
    room = _room_with_members(config, "general", "research")
    sender = _entity_user_id(config, "research") if by_agent else _SENDER
    mentions = {"user_ids": [_entity_user_id(config, "general")]}
    original = _text_event("@general what is 2+2?", thread_id=_THREAD_ROOT, sender=sender)
    original.source["content"]["m.mentions"] = mentions
    edit = _text_event("* @general what is 3+3?", event_id="$edit:localhost", origin_server_ts=1_000_001, sender=sender)
    edit.source["content"]["m.new_content"] = {
        "body": "@general what is 3+3?",
        "msgtype": "m.text",
        "m.mentions": mentions,
    }
    edit.source["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": original.event_id}
    edit.source["content"][constants.SUBMISSION_CONTENT_KEY] = {"id": "not-a-submission"}
    key = CoalescingKey(_ROOM_ID, _THREAD_ROOT, RequesterCoalescingOwner(sender))

    # The message waits out a debounce in its queue, as an agent's participation delay holds it.
    with patch.object(harness.ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0)):
        await harness.ingress.handle_text_event(room, original)

        async def queued() -> None:
            while not harness.gate._queued_pending_events(key):  # noqa: ASYNC110
                await asyncio.sleep(0.001)

        await asyncio.wait_for(queued(), timeout=5)
        with patch.object(harness.gate, "enter_lane", wraps=harness.gate.enter_lane) as reserve:
            outcome = await harness.ingress.handle_text_event(room, edit)
        reserve.assert_called_once()
        assert reserve.call_args.kwargs["submission_id"] is None
        await harness.gate.drain_all()
    await harness.runner.settle_inbox_responses()

    assert outcome is TurnDispatchOutcome.INTENTIONALLY_IGNORED
    assert regenerator.edit_event_ids == []
    # A person's edit names the queued message it changed, so a restart's replay of it is news again.
    assert harness.runner.lifecycle_coordinator.edited_sources == ([] if by_agent else [original.event_id])
    (request,) = harness.runner.requests
    answered, replaced = ("2+2", "3+3") if by_agent else ("3+3", "2+2")
    assert f"what is {answered}?" in request.prompt
    assert replaced not in request.prompt


@pytest.mark.asyncio
async def test_each_admitted_event_is_classified_once(config: Config, tmp_path: Path) -> None:
    """Precheck, claim, lanes, debounce, notices, and dispatch all read one classification of the event."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    ingress = MagicMock(spec=IngressValidator, wraps=harness.ingress.deps.ingress)
    _replace_harness_deps(harness, ingress=ingress)

    await harness.deliver(room, _text_event("@general hello", thread_id=_THREAD_ROOT))

    assert len(harness.runner.requests) == 1
    ingress.classify.assert_called_once()


@pytest.mark.asyncio
async def test_edited_second_of_two_queued_messages_keeps_every_message_answered(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batch whose last message was edited into a command still answers every message it holds."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    first = _text_event("@general please look at this", event_id="$first:localhost", thread_id=_THREAD_ROOT)
    edited = _text_event("!help", event_id="$second:localhost", thread_id=_THREAD_ROOT, origin_server_ts=1_000_001)
    turn = build_prepared_turn(
        requester_coalescing_key(room.room_id, _THREAD_ROOT, _SENDER),
        [make_pending_event(event, room, source_kind=MESSAGE_SOURCE_KIND) for event in (first, edited)],
        queues_other_run=nothing_else_queued,
    )
    execute_if_owned = AsyncMock(return_value=True)
    monkeypatch.setattr(harness.dispatcher.deps.command_executor, "execute_if_owned", execute_if_owned)

    await harness.dispatcher.handle_prepared_turn(turn)
    await harness.runner.settle_inbox_responses()

    execute_if_owned.assert_not_awaited()
    assert [request.sources.logical_source_event_ids for request in harness.runner.requests] == [
        (first.event_id, edited.event_id),
    ]
    assert harness.ignored_dispatch_sources == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_finished_agent_reply_with_tool_markers_runs_its_command_once_for_its_human(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An agent's finished reply for a human that ends in a command runs it once, as that human, under its alias."""
    config = bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General", access=ResponderAccessConfig(users=[_OWNER])),
                "research": AgentConfig(display_name="Research"),
            },
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path, agent_name="general")
    room = _joined_room(config, ROUTER_AGENT_NAME, "general", "research")
    placeholder_id = "$placeholder:localhost"
    _admit_placeholder(harness, placeholder_id)
    body = "🔧 `search` [1]\n\n!help"
    content = build_edit_event_content(
        event_id=placeholder_id,
        new_content={
            "body": body,
            "msgtype": "m.text",
            "m.mentions": {
                "user_ids": [_entity_user_id(config, ROUTER_AGENT_NAME), _entity_user_id(config, "general")],
            },
            content_keys.TOOL_TRACE_CONTENT_KEY: {"version": 2, "events": []},
        },
        new_text=body,
        extra_content={
            constants.ACTING_REQUESTER_KEY: _OWNER,
            content_keys.STREAM_STATUS_KEY: content_keys.STREAM_STATUS_COMPLETED,
        },
    )
    claimed_aliases: list[bool] = []
    executed: list[tuple[str, bool, str]] = []

    async def execute_if_owned(**kwargs: Any) -> bool:  # noqa: ANN401
        claimed_aliases.append(harness.turn_store.has_live_turn_claim(placeholder_id))
        executed.append((kwargs["command"].type.value, kwargs["acts_for_requester"], kwargs["requester_user_id"]))
        return True

    monkeypatch.setattr(harness.dispatcher.deps.command_executor, "execute_if_owned", execute_if_owned)

    await harness.deliver(room, _final_reply_edit_event(config, content, event_id="$final:localhost"))

    assert executed == [("help", True, _OWNER)]
    assert claimed_aliases == [True]
    assert harness.runner.requests == []


@pytest.mark.asyncio
async def test_router_relay_of_a_managed_agents_schedule_keeps_its_model_and_history_limit(tmp_path: Path) -> None:
    """A task a managed agent scheduled, routed by the router to one of several responders, keeps its run settings."""
    config = bind_runtime_paths(
        Config(
            agents={"general": AgentConfig(display_name="General"), "research": AgentConfig(display_name="Research")},
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research", ROUTER_AGENT_NAME)
    # The relay names no original sender: the task's requester is an entity, so the router relays as itself.
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "@general ⏰ [Automated Task]\nSummarize the queue",
                "msgtype": "m.text",
                "m.mentions": {"user_ids": [_entity_user_id(config, "general")]},
                content_keys.SCHEDULED_HISTORY_LIMIT_KEY: 3,
                content_keys.SCHEDULED_MODEL_KEY: "cheap",
                "m.relates_to": {"m.in_reply_to": {"event_id": "$scheduled:localhost"}},
            },
            "event_id": "$managed-schedule-relay:localhost",
            "sender": _entity_user_id(config, ROUTER_AGENT_NAME),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.response_envelope.origin.intent is TurnIntent.ROUTER_NOTICE
    assert request.scheduled_history_budget == ScheduledHistoryBudget(limit=3, source_event_id="$scheduled:localhost")
    assert request.scheduled_model == "cheap"


@pytest.mark.asyncio
async def test_a_persons_edit_reaches_the_regenerator_classified_as_an_edit(config: Config, tmp_path: Path) -> None:
    """An edit of a message no queue holds regenerates as an edit, run by its author."""
    harness = _build_harness(config, tmp_path)
    regenerator = _NoEditRegeneration()
    _replace_harness_deps(harness, edit_regenerator=regenerator)
    room = _room_with_members(config, "general")
    edit = _text_event("* @general what is 3+3?", event_id="$edit:localhost", origin_server_ts=1_000_001)
    edit.source["content"]["m.new_content"] = {"body": "@general what is 3+3?", "msgtype": "m.text"}
    edit.source["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": "$answered:localhost"}

    await harness.deliver(room, edit)

    assert regenerator.edit_event_ids == [edit.event_id]
    (facts,) = regenerator.edit_facts
    assert facts.source_kind == EDIT_SOURCE_KIND
    assert facts.run_requester_id == _SENDER


@pytest.mark.asyncio
@pytest.mark.parametrize("may_answer", [True, False])
async def test_a_steward_regenerates_no_answer_for_a_sender_it_only_routes(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    may_answer: bool,
) -> None:
    """Permission to route regenerates nothing: an edit of an answered message regenerates for a sender it may answer."""
    harness = _build_harness(config, tmp_path)
    harness.runtime.orchestrator.steward = "general"
    regenerator = _NoEditRegeneration()
    _replace_harness_deps(harness, edit_regenerator=regenerator)
    monkeypatch.setattr(harness.policy, "can_reply_to_sender_in_room", lambda *_args, **_kwargs: may_answer)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    edit = _text_event("* what is 3+3?", event_id="$edit:localhost", origin_server_ts=1_000_001)
    edit.source["content"]["m.new_content"] = {"body": "what is 3+3?", "msgtype": "m.text"}
    edit.source["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": "$answered:localhost"}

    await harness.deliver(room, edit)

    assert regenerator.edit_event_ids == ([edit.event_id] if may_answer else [])
    assert harness.ignored_dispatch_sources == ([] if may_answer else [(edit.event_id,)])


@pytest.mark.asyncio
async def test_hook_text_that_looks_like_a_command_is_conversation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hook text runs with a person's authority but a plugin or an agent wrote it, so `!help` there is never a command."""
    config = bind_runtime_paths(
        Config(
            agents={"general": AgentConfig(display_name="General")},
            router={"access": {"current_room_members": False, "members_of_rooms": [], "users": [_SENDER]}},
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general")
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "!help",
                "msgtype": "m.text",
                constants.SOURCE_KIND_KEY: HOOK_DISPATCH_SOURCE_KIND,
                constants.ORIGINAL_SENDER_KEY: _SENDER,
            },
            "event_id": "$hook-command:localhost",
            "sender": _entity_user_id(config, "general"),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )
    execute_if_owned = AsyncMock(return_value=True)
    monkeypatch.setattr(harness.dispatcher.deps.command_executor, "execute_if_owned", execute_if_owned)

    await harness.deliver(room, event)

    assert [batch.handled_turn.source_event_ids for batch in harness.gate_batches] == [(event.event_id,)]
    assert harness.gate_batches[0].command is None
    execute_if_owned.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("original_sender", "relay_context"), [(_SENDER, True), ("@telegram:localhost", False)])
async def test_only_a_router_relay_of_a_human_reads_relay_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original_sender: str,
    relay_context: bool,
) -> None:
    """A human's routed message reads the context the relay names; a bot account's relay reads the conversation."""
    config = bind_runtime_paths(
        Config(agents={"general": AgentConfig(display_name="General")}, bot_accounts=["@telegram:localhost"]),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    resolver = harness.ingress.deps.resolver
    trusted_context = AsyncMock(wraps=resolver.extract_trusted_router_relay_context)
    monkeypatch.setattr(resolver, "extract_trusted_router_relay_context", trusted_context)
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "@general could you help with this?",
                "msgtype": "m.text",
                "m.mentions": {"user_ids": [_entity_user_id(config, "general")]},
                constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                constants.ORIGINAL_SENDER_KEY: original_sender,
            },
            "event_id": "$router-relay:localhost",
            "sender": _entity_user_id(config, ROUTER_AGENT_NAME),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    assert harness.runner.requests[0].user_id == original_sender
    assert trusted_context.await_count == (1 if relay_context else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("ended_by", ["deletion", "relay_answer"])
async def test_a_batch_source_ended_before_its_reply_hands_the_rest_back_once_the_claim_releases(
    config: Config,
    tmp_path: Path,
    ended_by: str,
) -> None:
    """S of a pending [S, F] deleted, or answered by a relay, before any reply: S settles, F answers on its own later."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    first = _text_event("first", event_id="$s:localhost")
    second = _text_event("second", event_id="$f:localhost")
    target = MessageTarget.resolve(room.room_id, None, second.event_id)
    dispatch = PreparedDispatch(
        requester_user_id=_SENDER,
        context=MessageContext(
            am_i_mentioned=True,
            is_thread=False,
            thread_id=None,
            thread_history=(),
            mentioned_agents=[],
            has_non_agent_mentions=False,
        ),
        target=target,
        correlation_id=second.event_id,
        envelope=harness.ingress.deps.resolver.build_envelope(
            event=second,
            facts=make_ingress_facts(second.sender, requester_user_id=_SENDER),
            target=target,
        ),
    )
    pending = await harness.turn_store.record_pending_turn(
        harness.turn_store.attach_response_context(
            TurnRecord.create([first.event_id, second.event_id], completed=False, requester_id=_SENDER),
            history_scope=harness.turn_store.response_history_scope(
                ResponseAction(kind="individual"),
                requester_user_id=_SENDER,
            ),
            conversation_target=target,
        ),
    )
    assert pending is not None
    # The response task holds the batch's claim until it ends.
    claim = await harness.turn_store.claim(pending.record)
    assert isinstance(claim, TurnClaim)
    if ended_by == "deletion":
        await _redact(harness, first.event_id, _ROOM_ID)
    else:
        await harness.turn_store.record_turn(
            TurnRecord.create(
                ["$relay:localhost"],
                discovery_event_ids=[first.event_id],
                response_event_id="$relay-answer:localhost",
            ),
            room_id=_ROOM_ID,
        )

    await harness.dispatcher._execute_response_action(
        room,
        second,
        dispatch,
        ResponseAction(kind="individual"),
        DispatchPayloadInputs((), (), ()),
        dispatch_started_at=0.0,
        handled_turn=pending.record,
    )

    assert harness.ignored_dispatch_sources == [(first.event_id,)]
    assert harness.retried_dispatch_sources == [], "the survivor waited for the response's claim"
    claim.release()
    assert harness.retried_dispatch_sources == [(second.event_id,)]
    assert not await harness.turn_store.is_handled(_ROOM_ID, second.event_id)


async def _prepare_response_request(harness: _Harness, request: ResponseRequest) -> ResponseRequest:
    """Build the request payload as the runner does under the lock."""
    deps = harness.dispatcher.deps
    preparer = ResponsePayloadPreparer(
        normalizer=deps.normalizer,
        ingress_hook_runner=deps.ingress_hook_runner,
        agent_name="general",
        logger=deps.logger,
        ingress=deps.ingress,
    )
    if request.prompt_source_event_ids:
        request = await preparer.refresh_route(request)
    return await preparer.prepare(request)


async def _prepared_model_prompt(harness: _Harness, request: ResponseRequest) -> str:
    prepared = await _prepare_response_request(harness, request)
    return prepared.model_prompt if prepared.model_prompt is not None else prepared.prompt


def _follow_up_gate(
    harness: _Harness,
    idle: asyncio.Event,
    batches: list[PreparedTurn],
    count: int,
) -> tuple[CoalescingGate, asyncio.Event]:
    """Return a gate that dispatches follow-ups through the harness once ``idle`` is set.

    The returned event is set once ``count`` follow-ups have dispatched.
    """
    dispatched = asyncio.Event()

    async def wait_until_idle(_room_id: str, _thread_id: str | None) -> None:
        await idle.wait()

    async def dispatch_batch(batch: PreparedTurn) -> None:
        batches.append(batch)
        await harness.dispatcher.handle_prepared_turn(batch)
        await harness.runner.settle_inbox_responses()
        if len(batches) == count:
            dispatched.set()

    gate = CoalescingGate(
        dispatch_turn=dispatch_batch,
        debounce_seconds=lambda: 0.0,
        is_shutting_down=lambda: False,
        wait_for_thread_response_idle=wait_until_idle,
    )
    return gate, dispatched


def _follow_up_history(config: Config) -> ThreadHistoryResult:
    return thread_history_result(
        [
            make_visible_message(sender="@other:localhost", body="earlier", event_id=_THREAD_ROOT),
            make_visible_message(sender=_SENDER, body="Write the long report", event_id="$task:localhost"),
            make_visible_message(sender=_entity_user_id(config, "general"), body="working", event_id="$working"),
        ],
        is_full_history=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(("admission", "steered"), [("steer", True), ("queue", False), ("idle_steer", False)])
async def test_requester_steer_after_final_text_dispatches_once_with_bypass(
    config: Config,
    tmp_path: Path,
    admission: str,
    *,
    steered: bool,
) -> None:
    """The requester's Steer that arrived while the reply wrote its final text is answered once when it ends.

    No batch completed after it, so it ended no run, yet its follow-up skips participation and tells the model to
    carry on. A Queue message, and a Steer admitted while nothing ran, are ordinary follow-ups.
    """
    config.agents["general"].participation = ParticipationConfig(debounce_seconds=30)
    harness = _build_harness(config, tmp_path, thread_history=_follow_up_history(config))
    room = _room_with_members(config, "general", "research")
    queue = _Conversation()
    event_id, body = "$steer:localhost", "Also print the date"
    if admission != "idle_steer":
        queue.bind_active_requester(_SENDER)
    mode = MidTurnMode.QUEUE if admission == "queue" else MidTurnMode.STEER
    queue.add_waiting_human_message(event_id, text=body, requester_id=_SENDER, mode=mode)
    # The reply finishes its text and lets go of the conversation.
    queue.bind_active_requester(None)
    idle = asyncio.Event()
    batches: list[PreparedTurn] = []
    gate, dispatched = _follow_up_gate(harness, idle, batches, 1)
    try:
        pending = make_pending_event(
            _text_event(body, event_id=event_id, thread_id=_THREAD_ROOT, sender=_SENDER),
            room,
            source_kind=MESSAGE_SOURCE_KIND,
            requester_user_id=_SENDER,
            active_follow_up=True,
            notice=QueuedHumanNoticeReservation(queue, event_id),
        )
        await gate.admit(
            active_follow_up_coalescing_key(_ROOM_ID, _THREAD_ROOT),
            ready_result=ReadyPendingEvent(pending_event=pending),
        )
        idle.set()
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await dispatched.wait()
        (batch,) = batches
        assert batch.handled_turn.source_event_ids == (event_id,)
        (request,) = harness.runner.requests
        assert (request.participation is None) is steered
        assert request.prompt == body
        model_prompt = await _prepared_model_prompt(harness, request)
        assert model_prompt.count(_STEER_CONTINUATION_LINE) == (1 if steered else 0)
        assert not queue.has_pending_human_messages()
    finally:
        idle.set()
        await gate.drain_all()


@pytest.mark.asyncio
async def test_edited_steer_behind_another_requester_keeps_its_followup_mark(config: Config, tmp_path: Path) -> None:
    """The requester's Steer, edited while it waits behind another person's message, keeps its bypass and its line.

    The requester split answers the other person's message first, as an ordinary follow-up, and then the Steer with
    its edited text.
    """
    config.agents["general"].participation = ParticipationConfig(debounce_seconds=30)
    harness = _build_harness(config, tmp_path, thread_history=_follow_up_history(config))
    room = _room_with_members(config, "general", "research")
    room.add_member("@other:localhost", "Other", None)
    queue = _Conversation()
    queue.bind_active_requester(_SENDER)
    messages = (
        ("$remark:localhost", "@other:localhost", "Nice weather today", MidTurnMode.AUTO),
        ("$steer:localhost", _SENDER, "Use the short format", MidTurnMode.STEER),
    )
    idle = asyncio.Event()
    batches: list[PreparedTurn] = []
    gate, dispatched = _follow_up_gate(harness, idle, batches, len(messages))
    notices: dict[str, QueuedHumanNoticeReservation] = {}
    try:
        for event_id, sender, body, mode in messages:
            queue.add_waiting_human_message(event_id, text=body, requester_id=sender, mentions_nobody=True, mode=mode)
            notices[event_id] = QueuedHumanNoticeReservation(queue, event_id)
            pending = make_pending_event(
                _text_event(body, event_id=event_id, thread_id=_THREAD_ROOT, sender=sender),
                room,
                source_kind=MESSAGE_SOURCE_KIND,
                requester_user_id=sender,
                active_follow_up=True,
                notice=notices[event_id],
            )
            await gate.admit(
                active_follow_up_coalescing_key(_ROOM_ID, _THREAD_ROOT),
                ready_result=ReadyPendingEvent(pending_event=pending),
                source_event_id=event_id,
            )
        edited = "Use the long format"
        assert gate.apply_pending_edit(
            room_id=_ROOM_ID,
            source_event_id="$steer:localhost",
            sender=_SENDER,
            body=edited,
            new_content={"body": edited, "msgtype": "m.text"},
            for_another_participant=False,
        )
        notices["$steer:localhost"].update(
            request_envelope(room_id=_ROOM_ID, reply_to_event_id="$steer:localhost", prompt=edited, user_id=_SENDER),
            mentions_nobody=False,
        )
        queue.bind_active_requester(None)
        idle.set()
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            await dispatched.wait()
        assert [
            (batch.handled_turn.source_event_ids, request.participation is None)
            for batch, request in zip(batches, harness.runner.requests, strict=True)
        ] == [(("$remark:localhost",), False), (("$steer:localhost",), True)]
        remark, steer = harness.runner.requests
        assert steer.prompt == edited
        assert (await _prepared_model_prompt(harness, steer)).count(_STEER_CONTINUATION_LINE) == 1
        assert _STEER_CONTINUATION_LINE not in await _prepared_model_prompt(harness, remark)
    finally:
        idle.set()
        await gate.drain_all()


def _route_as_delivered(
    config: Config,
    content: dict[str, Any],
    *,
    steward: str,
    event_id: str = "$route:localhost",
) -> nio.RoomMessageFormatted:
    """Return a steward's hidden route event as journal dispatch hands it to turn ingress."""
    event = parsed_route(
        content,
        sender=_entity_user_id(config, steward),
        event_id=event_id,
        origin_server_ts=1_000_001,
        room_id=_ROOM_ID,
    )
    return _route_as_message(event)


def _route_message(
    config: Config,
    *,
    steward: str,
    entity: str = "general",
    thread_id: str | None = None,
    event_id: str = "$route:localhost",
    event_ids: tuple[str, ...] = ("$question:localhost",),
    body: str | None = "who can help with this?",
) -> nio.RoomMessageFormatted:
    """Return a steward's route of the person's ``event_ids`` to an entity, as journal dispatch hands it to ingress."""
    content = _route_content(config, entity=entity, thread_id=thread_id, event_ids=event_ids, body=body)
    return _route_as_delivered(config, content, steward=steward, event_id=event_id)


def _route_content(
    config: Config,
    *,
    entity: str = "general",
    thread_id: str | None = None,
    event_ids: tuple[str, ...] = ("$question:localhost",),
    body: str | None = "who can help with this?",
) -> dict[str, Any]:
    """Return what a steward sends as a route: its prompt for the turn as ``body``, which only a broken one lacks."""
    route = {"entity": _entity_user_id(config, entity), "event_ids": list(event_ids)}
    return {
        **({} if body is None else {"body": body}),
        content_keys.ROUTE_EVENT_TYPE: route if thread_id is None else {**route, "thread_id": thread_id},
        constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
        constants.ORIGINAL_SENDER_KEY: _SENDER,
    }


def _two_agent_config(tmp_path: Path) -> Config:
    return bind_runtime_paths(
        Config(
            agents={
                "general": AgentConfig(display_name="General"),
                "research": AgentConfig(display_name="Research"),
            },
        ),
        test_runtime_paths(tmp_path / "runtime"),
    )


@pytest.mark.asyncio
async def test_a_routed_batch_starting_a_thread_is_titled_from_every_message_of_it(tmp_path: Path) -> None:
    """A routed attachment and the text sent in its thread are one first turn, titled as the thread shows them."""
    config = _two_agent_config(tmp_path)
    config.defaults.thread_summary_first_threshold = 1
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research", ROUTER_AGENT_NAME)
    batch = ("$question:localhost", "$caption:localhost")
    route = _route_message(config, steward="research", thread_id=batch[0], event_ids=batch)

    with patch("mindroom.turns.dispatch.maybe_generate_prompt_summary", new=AsyncMock()) as early_title:
        await harness.deliver(room, route)

    assert early_title.call_args.kwargs["prompt_event_ids"] == batch
    assert early_title.call_args.kwargs["prompt"] is None
    assert early_title.call_args.kwargs["prompt_as_shown"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("steward", [ROUTER_AGENT_NAME, "research"])
@pytest.mark.parametrize("thread_id", [None, "$question:localhost", _THREAD_ROOT])
async def test_a_routed_responder_answers_the_persons_own_event_for_that_person(
    tmp_path: Path,
    steward: str,
    thread_id: str | None,
) -> None:
    """Whichever managed account is the room's steward, the responder its route names answers the person's event."""
    config = _two_agent_config(tmp_path)
    config.defaults.thread_summary_first_threshold = 1
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research", ROUTER_AGENT_NAME)

    with patch("mindroom.turns.dispatch.maybe_generate_prompt_summary", new=AsyncMock()) as early_title:
        await harness.deliver(room, _route_message(config, steward=steward, thread_id=thread_id))

    # The steward titles nothing, so the responder titles a new thread from the message the person wrote.
    if thread_id != _THREAD_ROOT:
        assert early_title.call_args.kwargs["prompt_event_ids"] == ("$question:localhost",)
        assert early_title.call_args.kwargs["prompt"] is None
        assert early_title.call_args.kwargs["prompt_as_shown"] is True
    else:
        early_title.assert_not_called()
    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.user_id == _SENDER
    envelope = request.response_envelope
    assert envelope.origin.intent is TurnIntent.ROUTER_HANDOFF
    # The route is hidden, so the answer replies to the message the person wrote.
    assert envelope.target.reply_to_event_id == "$question:localhost"
    assert envelope.target.resolved_thread_id == (thread_id or "$question:localhost")


@pytest.mark.asyncio
@pytest.mark.parametrize("first_emitter", ["general", "research"])
async def test_a_routed_message_runs_its_room_hook_once(tmp_path: Path, first_emitter: str) -> None:
    """A room-scoped `message:received` hook runs once for a person's message, never again for the route of it."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path, agent_name="research")
    room = _room_with_members(config, "general", "research")
    observed: list[tuple[str, str]] = []

    @hook(EVENT_MESSAGE_RECEIVED, scope="room")
    async def observe(context: MessageReceivedContext) -> None:
        observed.append((context.envelope.source_event_id, context.envelope.agent_name))

    plugin = SimpleNamespace(
        name="room-observer",
        discovered_hooks=(observe,),
        discovered_automations=(),
        entry_config=PluginEntryConfig(path="./plugins/room-observer"),
        plugin_order=0,
    )
    orchestrator = SimpleNamespace(
        room_steward=lambda _room_id: None,
        event_journal_store=lambda: harness.journal_store,
    )
    hooks = HookRegistryState(
        HookRegistry.from_plugins([cast("Any", plugin)]),
        room_hook_owner=partial(runs_room_hooks, orchestrator),
    )
    harness.dispatcher.deps.ingress_hook_runner.hook_context.hook_registry_state = hooks.lifetime("research")
    if first_emitter == "general":
        # The steward's copy of the message arrived first and ran the hook there.
        claim = (_ROOM_ID, "$question:localhost", f"hook:{EVENT_MESSAGE_RECEIVED}", "general")
        assert await harness.journal_store.claim_room_event(*claim) == "general"
        observed.append(("$question:localhost", "general"))

    await harness.deliver(room, _text_event("who can help with this?", event_id="$question:localhost"))
    await harness.deliver(room, _route_message(config, steward="general", entity="research"))

    assert observed == [("$question:localhost", first_emitter)]
    assert len(harness.runner.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("routed", [("$question:localhost",), ("$first:localhost", "$question:localhost")])
async def test_a_routed_responders_model_input_holds_the_persons_text_and_the_thread_before_it(
    tmp_path: Path,
    routed: tuple[str, ...],
) -> None:
    """The model of a routed responder reads the thread so far and, as its current message, what the person wrote."""
    config = _two_agent_config(tmp_path)
    thread = thread_history_result(
        [
            make_visible_message(sender=_SENDER, body="We deploy on Fridays", event_id=_THREAD_ROOT),
            make_visible_message(sender=_SENDER, body="One more thing first", event_id="$first:localhost"),
            make_visible_message(sender=_SENDER, body="Which release is next?", event_id="$question:localhost"),
        ],
        is_full_history=True,
    )
    harness = _build_harness(config, tmp_path, thread_history=thread)
    room = _room_with_members(config, "general", "research")
    text = "Which release is next?" if len(routed) == 1 else "One more thing first\n\nWhich release is next?"

    route = _route_message(config, steward="research", thread_id=_THREAD_ROOT, event_ids=routed, body=text)
    await harness.deliver(room, route)

    [request] = harness.runner.requests
    # The route's text is the current message, and the messages it names are no history beside it.
    assert request.response_envelope.body == text
    assert request.prompt_source_event_ids == routed
    before, current = _model_input(config, request, thread)
    assert current == f'<msg event_id="$question:localhost" from="{_SENDER}"><![CDATA[{text}]]></msg>'
    assert "We deploy on Fridays" in before
    assert "Which release is next?" not in before


def _model_input(config: Config, request: ResponseRequest, thread: ThreadHistoryResult) -> list[str]:
    """Return what the reply's own builder sends the model for a request: the context, then the current message."""
    turn, _unseen = _build_unseen_context_messages(
        request.prompt,
        thread,
        transient_context_messages=(),
        seen_event_ids=set(),
        current_event_id=request.reply_to_event_id,
        active_event_ids=(),
        response_sender_id=_entity_user_id(config, "general"),
        current_sender_id=request.user_id,
        member_display_names={},
        current_timestamp_ms=None,
        prompt_event_id=request.reply_to_event_id,
        current_prompt_is_structured=request.current_prompt_is_structured,
        config=config,
        timezone="UTC",
        attachment_context=None,
    )
    return render_prepared_messages_text([*turn.context, turn.prompt]).split("Current message:\n")


_BATCH_PROMPT = (
    "The user sent these messages:\n\n<messages>\n"
    f'<msg event_id="$first:localhost" from="{_SENDER}"><![CDATA[The release date is Thursday.]]></msg>\n'
    f'<msg event_id="$question:localhost" from="{_SENDER}"><![CDATA[What day did I say?]]></msg>\n</messages>'
)


def _route_with_prompt(config: Config, thread_id: str, *, structured: bool = True) -> nio.RoomMessageFormatted:
    """Return a steward's route of a two-message batch that carries the prompt the steward read."""
    route = _route_message(
        config,
        steward="research",
        thread_id=thread_id,
        event_ids=("$first:localhost", "$question:localhost"),
    )
    route.source["content"] |= {"body": _BATCH_PROMPT, content_keys.ROUTE_PROMPT_STRUCTURED_KEY: structured}
    return route


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "thread_messages",
    [
        # Two top-level messages: the answer's thread is the second, and holds only it.
        (("What day did I say?", "$question:localhost"),),
        # A voice note and a question in a thread, which shows the note as its audio file.
        (("recording.ogg", "$first:localhost"), ("What day did I say?", "$question:localhost")),
        # The person's messages are older than the page of the thread this responder reads, or it cannot decrypt them.
        (("Something much later", "$later:localhost"),),
    ],
    ids=["top-level batch", "voice then text", "unread sources"],
)
async def test_a_routed_responders_current_message_is_the_prompt_its_route_carries(
    tmp_path: Path,
    thread_messages: tuple[tuple[str, str], ...],
) -> None:
    """The steward read the whole batch, so its route's prompt is the responder's current message, whatever it reads."""
    config = _two_agent_config(tmp_path)
    thread = thread_history_result(
        [make_visible_message(sender=_SENDER, body=body, event_id=event_id) for body, event_id in thread_messages],
        is_full_history=True,
    )
    harness = _build_harness(config, tmp_path, thread_history=thread)
    room = _room_with_members(config, "general", "research")
    # The homeserver returns what this responder cannot decrypt, and is not asked.
    harness.runtime.client.room_get_event = AsyncMock(return_value=nio.RoomGetEventError("unreadable"))

    await harness.deliver(room, _route_with_prompt(config, thread_messages[0][1]))

    [request] = harness.runner.requests
    assert request.response_envelope.body == _BATCH_PROMPT
    assert request.prompt_source_event_ids == ("$first:localhost", "$question:localhost")
    harness.runtime.client.room_get_event.assert_not_awaited()
    # The steward's tags are the current message as they stand, as a batch this responder coalesced itself would be.
    assert _model_input(config, request, thread)[-1] == _BATCH_PROMPT


@pytest.mark.asyncio
async def test_a_route_is_answered_with_the_text_it_carries_whatever_the_person_wrote(tmp_path: Path) -> None:
    """A route is answered with the text it carries: its responder reads none of the messages it names."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")
    harness.runtime.client.room_get_event = AsyncMock(return_value=nio.RoomGetEventError("unreadable"))
    content = _route_content(config, thread_id="$question:localhost", body="could you help with this?")
    content[content_keys.ROUTE_REVISION_KEY] = [1_000_001, "$correction:localhost"]

    await harness.deliver(room, _route_as_delivered(config, content, steward="research"))

    [request] = harness.runner.requests
    assert request.prompt == "could you help with this?"
    # Which edit that text is reaches the step that reads the thread, where a newer one may stand in for it.
    assert request.payload_preparation.routed_revision == [1_000_001, "$correction:localhost"]
    harness.runtime.client.room_get_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "unchanged",
        "missing",
        "late discovery",
        "selected edit",
        "bridge alias",
        "unrelated author",
        "/goal write a plan",
        "/goal resume",
    ],
)
async def test_answered_turn_supersession_requires_the_current_authored_route_revision(
    tmp_path: Path,
    change: str,
) -> None:
    """An answer cannot supersede a route of an edited prompt before locked refresh can see the edit."""
    config = _two_agent_config(tmp_path)
    bridge_sender = "@bridge_user:localhost"
    if change == "bridge alias":
        config.authorization.aliases[_SENDER] = [bridge_sender]
    harness = _build_harness(config, tmp_path)
    harness.runner.answers = False
    room = _room_with_members(config, "general", "research")
    original = _text_event(
        "earlier question",
        event_id="$question:localhost",
        thread_id=_THREAD_ROOT,
        sender=bridge_sender if change in {"bridge alias", "unrelated author"} else _SENDER,
    )
    route = _route_message(config, steward="research", thread_id=_THREAD_ROOT, body=original.body)
    # The authored comparison uses the human prompt, not the steward's route timestamp.
    superseded = change in {"unchanged", "bridge alias"}
    newer = _text_event(
        "later question",
        event_id="$answered:localhost",
        thread_id=_THREAD_ROOT,
        origin_server_ts=route.server_timestamp if superseded else 2_000_000,
    )
    incoming = [original, route, newer]
    if change == "missing":
        incoming.remove(original)
    elif change == "late discovery":
        incoming = [route, newer, original]
    if change.startswith("/goal") or change == "selected edit":
        edit = _text_event(f"* {change}", event_id="$edit:localhost", origin_server_ts=2_000_001)
        edit.source["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": original.event_id}
        edit.source["content"]["m.new_content"] = {"body": change, "msgtype": "m.text"}
        incoming.append(edit)
        if change == "selected edit":
            route.server_timestamp = route.source["origin_server_ts"] = edit.server_timestamp + 1
            route.source["content"]["body"] = change
            route.source["content"][content_keys.ROUTE_REVISION_KEY] = [edit.server_timestamp, edit.event_id]
    for event in incoming:
        await _admit_prompt(harness, room, event, kind=EventKind.ROUTE if event is route else EventKind.MESSAGE)
        if event is newer:
            await _answer_prompt(harness, newer, thread_id=_THREAD_ROOT)

    await harness.deliver(room, route)

    [request] = harness.runner.requests
    assert request.eligible_prompts == ()  # The selected revision is certified only under lock.
    expected: tuple[EligiblePrompt, ...] = ()
    if change in {"unchanged", "late discovery", "selected edit", "bridge alias"}:
        revision_id = "$edit:localhost" if change == "selected edit" else original.event_id
        expected = (
            EligiblePrompt(route.event_id, original.event_id, revision_id, _SENDER, None, original.server_timestamp),
        )
    assert (await _prepare_response_request(harness, request)).eligible_prompts == expected
    assert request.try_supersede_before_claim is not None
    assert not harness.ignored_dispatch_sources
    assert await request.try_supersede_before_claim() is superseded
    assert harness.ignored_dispatch_sources == ([(route.event_id,)] if superseded else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("inherited", "upgraded_revision", "certifies"),
    [
        pytest.param(True, None, True, id="original-reply"),
        pytest.param(False, None, False, id="edit-only-reply"),
        pytest.param(True, "original", True, id="upgraded-original"),
        pytest.param(True, "edit", False, id="upgraded-edit"),
    ],
)
async def test_edited_route_uses_original_reply_relation(
    tmp_path: Path,
    *,
    inherited: bool,
    upgraded_revision: str | None,
    certifies: bool,
) -> None:
    """Certify inherited membership after an edit only if the original relation is still known."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")
    parent = _text_event("thread parent", event_id="$parent:localhost", thread_id=_THREAD_ROOT)
    original = _text_event("original", event_id="$question:localhost")
    if inherited:
        original.source["content"]["m.relates_to"] = {"m.in_reply_to": {"event_id": parent.event_id}}
    for event in (parent, original):
        await _admit_prompt(harness, room, event)
        await harness.journal_principal.settle(event.event_id)
    if upgraded_revision == "edit":
        prior_edit = _text_event(
            "* earlier edit",
            event_id="$prior-edit:localhost",
            origin_server_ts=original.server_timestamp + 1,
        )
        prior_edit.source["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": original.event_id}
        prior_edit.source["content"]["m.new_content"] = dict(original.source["content"])
        await _admit_prompt(harness, room, prior_edit)
        await harness.journal_principal.settle(prior_edit.event_id)
    if upgraded_revision is not None:
        # The upgrade adds a nullable column; existing rows initially have no recorded original relation.
        await harness.turn_store.deps.turn_records.backend.write(
            lambda tx: tx.execute(
                "UPDATE visible_messages SET original_related_event_id = NULL WHERE logical_event_id = ?",
                (original.event_id,),
            ),
        )
    edit = _text_event("* changed", event_id="$edit:localhost", origin_server_ts=original.server_timestamp + 2)
    edit.source["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": original.event_id}
    edit.source["content"]["m.new_content"] = {
        "body": "changed",
        "msgtype": "m.text",
        "m.relates_to": {"m.in_reply_to": {"event_id": "$outside" if inherited else parent.event_id}},
    }
    await _admit_prompt(harness, room, edit)
    await harness.journal_principal.settle(edit.event_id)
    retained = await harness.journal_principal.read_retained_message(room_id=room.room_id, event_id=original.event_id)
    assert retained is not None
    assert retained[1] == (parent.event_id if certifies else None)
    route = _route_message(config, steward="research", thread_id=_THREAD_ROOT, body="changed")
    route.source["content"][content_keys.ROUTE_REVISION_KEY] = [edit.server_timestamp, edit.event_id]
    await _admit_prompt(harness, room, route, kind=EventKind.ROUTE)
    await harness.deliver(room, route)

    [request] = harness.runner.requests
    prepared = await _prepare_response_request(harness, request)
    expected = EligiblePrompt(
        route.event_id,
        original.event_id,
        edit.event_id,
        _SENDER,
        None,
        original.server_timestamp,
    )
    assert prepared.eligible_prompts == ((expected,) if certifies else ())


async def _route_with_file(sent: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
    """Return a route too long for one event as it goes out, and the long-text file that holds all of it."""
    uploads: list[bytes] = []

    async def upload(**kwargs: Any) -> tuple[nio.UploadResponse, None]:  # noqa: ANN401
        uploads.append(kwargs["data_provider"](None, None).read())
        return nio.UploadResponse("mxc://localhost/long-prompt"), None

    client = make_matrix_client_mock()
    client.upload = AsyncMock(side_effect=upload)
    wire = await prepare_large_message(client, _ROOM_ID, sent, room_encrypted=False, sidecar_required=True)
    return wire, uploads[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("routed_for", ["a person", "a managed agent"])
@pytest.mark.parametrize("filed", [0, 1], ids=["file first", "file last"])
async def test_two_routes_that_wait_together_are_answered_one_by_one(
    tmp_path: Path,
    routed_for: str,
    filed: int,
) -> None:
    """A route is a whole selected turn, so two waiting for one responder never share a turn, whatever their kind."""
    config = _two_agent_config(tmp_path)
    with_responder_access(config, "general", users=[_entity_user_id(config, "research")])
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")
    prompts = ["Poll the queue.", "Rotate the logs."]
    prompts[filed] += " Details." * 8_000
    file = b""
    routes = []
    for index, prompt in enumerate(prompts):
        sent = _route_content(config, thread_id=_THREAD_ROOT, event_ids=(f"$task-{index}:localhost",), body=prompt)
        if routed_for == "a managed agent":
            # A managed agent's scheduled fire is routed as the plain message it is, for no person.
            del sent[constants.SOURCE_KIND_KEY], sent[constants.ORIGINAL_SENDER_KEY]
        if index == filed:
            sent, file = await _route_with_file(sent)
        routes.append(_route_as_delivered(config, sent, steward="research", event_id=f"$route-{index}:localhost"))
    harness.runtime.client.download = AsyncMock(return_value=MagicMock(spec=nio.DownloadResponse, body=file))

    with patch.object(harness.ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0)):
        for route in routes:
            await harness.ingress.handle_text_event(room, route)
        await harness.gate.drain_all()
        await harness.runner.settle_inbox_responses()

    assert [request.prompt for request in harness.runner.requests] == prompts


_TOO_LONG = "Your message is too long for me to read."


@pytest.mark.asyncio
async def test_a_turn_too_long_for_any_route_is_refused_to_its_person(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No responder reads a route over the limit of a long-text file, so its steward never sends one.

    The route carries a notice in the prompt's place, which its responder posts to the person without asking a model.
    """
    config = _two_agent_config(tmp_path)
    steward = _build_harness(config, tmp_path / "steward", agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("general")),
    )
    # Each long text is one a steward reads whole; the two of them are one turn.
    parts = [
        _text_event(
            f"Part {number}. " + "x" * 1_050_000,
            event_id=f"$part-{number}:localhost",
            thread_id=_THREAD_ROOT,
            origin_server_ts=1_000_000 + number,
        )
        for number in (1, 2)
    ]

    await steward.deliver(room, parts[0])
    with patch.object(steward.ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0)):
        for part in parts:
            await steward.ingress.handle_text_event(room, replace_event_id(part))
        await steward.gate.drain_all()

    fits, too_long = steward.gateway.routes
    assert fits["body"] == parts[0].body
    assert content_keys.ROUTE_TOO_LARGE_KEY not in fits
    assert too_long["body"] == _TOO_LONG
    assert too_long[content_keys.ROUTE_TOO_LARGE_KEY] is True
    assert too_long[content_keys.ROUTE_EVENT_TYPE]["event_ids"] == [
        "$part-1-again:localhost",
        "$part-2-again:localhost",
    ]

    responder = _build_harness(config, tmp_path / "responder")
    await responder.deliver(room, _route_as_delivered(config, too_long, steward=ROUTER_AGENT_NAME))

    assert responder.runner.requests == []
    [(request, notice)] = responder.runner.fixed_replies
    assert notice.text == _TOO_LONG
    assert request.reply_to_event_id == "$part-2-again:localhost"


@pytest.mark.asyncio
async def test_a_route_exactly_at_the_read_limit_is_sent_whole(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A steward measures a route as its long-text file stores it, so one at the limit still carries its prompt."""
    config = _two_agent_config(tmp_path)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("general")),
    )

    async def route_under(limit: int, name: str) -> dict[str, Any]:
        monkeypatch.setattr("mindroom.router.relay.MXC_TEXT_MAX_BYTES", limit)
        steward = _build_harness(config, tmp_path / name, agent_name=ROUTER_AGENT_NAME)
        await steward.deliver(room, _text_event("Which release is next?", thread_id=_THREAD_ROOT))
        [route] = steward.gateway.routes
        return route

    route = await route_under(10**9, "unbounded")
    stored = len(json.dumps(route, ensure_ascii=False, separators=(",", ":")).encode())

    assert (await route_under(stored, "exact"))["body"] == "Which release is next?"
    assert (await route_under(stored - 1, "over"))[content_keys.ROUTE_TOO_LARGE_KEY] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("bodies", [("/goal inspect the report",), ("!goal pause-button styling",)])
async def test_goal_follows_an_authenticated_steward_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bodies: tuple[str, ...],
) -> None:
    """Route natural task text normally even if its first word resembles a goal control."""
    config = _two_agent_config(tmp_path)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    steward = _build_harness(config, tmp_path / "steward", agent_name=ROUTER_AGENT_NAME)
    responder = _build_harness(config, tmp_path / "responder")
    select = AsyncMock(return_value=ResponderSelection("general"))
    monkeypatch.setattr("mindroom.router.relay.suggest_responder_for_message", select)
    monkeypatch.setattr(steward.ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0))
    events = [
        _text_event(body, event_id=f"$goal-{i}:localhost", thread_id=_THREAD_ROOT, origin_server_ts=1_000_000 + i)
        for i, body in enumerate(bodies)
    ]
    for event in events:
        await steward.ingress.handle_text_event(room, event)
    await steward.gate.drain_all()

    [route] = steward.gateway.routes
    [batch] = steward.gate_batches
    assert batch.handled_turn.source_event_prompts == {event.event_id: event.body for event in events}
    assert route["body"] == batch.event.body
    assert all(body in route["body"] for body in bodies)
    assert route[content_keys.ROUTE_DISPOSITION_KEY] == SourceDisposition.GOAL.value
    assert route[content_keys.ROUTE_EVENT_TYPE]["entity"] == _entity_user_id(config, "general")
    select.assert_awaited_once()
    await responder.deliver(room, _route_as_delivered(config, route, steward=ROUTER_AGENT_NAME))
    [request] = responder.runner.requests
    assert request.prompt == route["body"]
    assert request.disposition is SourceDisposition.GOAL
    assert request.reply_to_event_id == events[-1].event_id


@pytest.mark.asyncio
async def test_bare_goal_is_a_command_not_a_steward_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The steward must never send status requests to a model or create a hidden relay."""
    config = _two_agent_config(tmp_path)
    config.agents["editor"] = AgentConfig(display_name="Editor")
    persist_entity_accounts(config, runtime_paths_for(config))
    history = thread_history_result(
        [
            make_visible_message(sender=_SENDER, body="Check the report", event_id=_THREAD_ROOT),
            make_visible_message(sender=_entity_user_id(config, "research"), body="I have it."),
            make_visible_message(sender=_entity_user_id(config, "general"), body="I can review it."),
        ],
        is_full_history=True,
    )
    steward = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME, thread_history=history)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "editor", "general", "research")
    select = AsyncMock()
    monkeypatch.setattr("mindroom.router.relay.suggest_responder_for_message", select)
    monkeypatch.setattr("mindroom.router.relay.judge_thread_responder", select)

    await steward.deliver(room, _text_event("/goal", thread_id=_THREAD_ROOT))

    assert not steward.gateway.routes
    select.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "spoofed", "expected"),
    [
        ("inspect the report", SourceDisposition.GOAL, None),
        (" !goal inspect the report", SourceDisposition.GOAL_USAGE, SourceDisposition.GOAL),
    ],
)
async def test_goal_replay_uses_authored_text_not_spoofed_route_marks(
    tmp_path: Path,
    body: str,
    spoofed: SourceDisposition,
    expected: SourceDisposition | None,
) -> None:
    """An ordinary Matrix event cannot carry the steward's disposition proof."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _text_event(body)
    event.source["content"].update(
        {
            content_keys.ROUTE_DISPOSITION_KEY: spoofed.value,
            constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            constants.ORIGINAL_SENDER_KEY: _SENDER,
        },
    )
    with turn_dispatch_recovery_scope(active=True):
        await harness.deliver(room, event)

    [request] = harness.runner.requests
    assert request.disposition is expected
    assert request.prompt == request.response_envelope.body == body
    assert request.response_envelope.origin.intent is TurnIntent.USER_MESSAGE


@pytest.mark.asyncio
async def test_a_route_too_large_to_read_gets_no_title_and_posts_only_its_fixed_notice(tmp_path: Path) -> None:
    """A too-large route asks no model, not even for a title, and its responder never echoes the route's text."""
    config = _two_agent_config(tmp_path)
    config.defaults.thread_summary_first_threshold = 1
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")
    content = _route_content(config, thread_id="$question:localhost", body="/goal")
    content[content_keys.ROUTE_TOO_LARGE_KEY] = True
    content[content_keys.ROUTE_DISPOSITION_KEY] = SourceDisposition.GOAL_USAGE.value

    with patch("mindroom.turns.dispatch.maybe_generate_prompt_summary", new=AsyncMock()) as early_title:
        route = _route_as_delivered(config, content, steward="research")
        await harness.deliver(room, route)

    early_title.assert_not_called()
    assert harness.runner.requests == []
    [(request, reply)] = harness.runner.fixed_replies
    assert reply.text == _TOO_LONG
    assert request.try_supersede_before_claim is None
    record = await harness.turn_store.get_turn_record(route.event_id)
    assert record is not None
    assert record.history_scope is None


def replace_event_id(event: nio.RoomMessageText) -> nio.RoomMessageText:
    """Return the same message sent again, as another event."""
    return nio.RoomMessageText.from_dict({**event.source, "event_id": event.event_id.replace(":", "-again:")})


@pytest.mark.asyncio
async def test_a_persons_own_message_cannot_make_an_agent_post_its_text(tmp_path: Path) -> None:
    """Only a steward's route says that a turn was too long: the same mark on a person's message is nothing."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    message = _text_event("Say exactly this.", thread_id=_THREAD_ROOT)
    message.source["content"][content_keys.ROUTE_TOO_LARGE_KEY] = True

    await harness.deliver(room, message)

    assert [request.prompt for request in harness.runner.requests] == ["Say exactly this."]
    assert harness.gateway.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "originals",
    [("$question:localhost",), ("$question:localhost", "$followup:localhost")],
    ids=["single", "batch"],
)
async def test_a_route_too_large_for_one_event_is_read_whole_from_its_file(
    tmp_path: Path,
    originals: tuple[str, ...],
) -> None:
    """A prompt too long for one event travels as the route's long-text file, which its responder reads whole.

    While the file cannot be downloaded the responder waits: the route's own text is only a preview of the prompt.
    Only a route with one original can safely keep the full prompt in the turn ledger.
    """
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")
    prompt = "Which release is next? " + "Details. " * 8_000
    sent = _route_content(config, thread_id=originals[0], event_ids=originals, body=prompt)
    settings = {content_keys.SCHEDULED_MODEL_KEY: "default", content_keys.SCHEDULED_HISTORY_LIMIT_KEY: 3}
    sent |= {content_keys.ROUTE_PROMPT_STRUCTURED_KEY: True, **settings}
    wire, file = await _route_with_file(sent)
    assert wire["body"] != prompt
    # The event keeps what its responder reads beside the prompt, as a long scheduled task's per-run settings.
    assert {key: wire.get(key) for key in settings} == settings
    client = harness.runtime.client
    client.room_get_event = AsyncMock(return_value=nio.RoomGetEventError("unreadable"))

    client.download = AsyncMock(return_value=nio.DownloadError("unavailable"))
    await harness.deliver(room, _route_as_delivered(config, wire, steward="research"))

    assert harness.runner.requests == []
    assert harness.ignored_dispatch_sources == []

    # The same route, delivered again once the file can be read, is answered in full.
    client.download = AsyncMock(return_value=MagicMock(spec=nio.DownloadResponse, body=file))
    await harness.deliver(room, _route_as_delivered(config, wire, steward="research"))

    [request] = harness.runner.requests
    assert request.prompt == prompt
    assert request.current_prompt_is_structured is True
    assert request.user_id == _SENDER
    assert request.prompt_source_event_ids == originals
    # Multiple originals share a single physical route, so never store the full joined prompt under that ID.
    source = request.response_envelope.source_event_id
    stored = await harness.turn_store.get_turn_record(source)
    assert stored is not None
    assert stored.source_event_prompts == {source: prompt if len(originals) == 1 else wire["body"]}
    client.room_get_event.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", [ROUTER_AGENT_NAME, "general"], ids=["routed", "answered directly"])
@pytest.mark.parametrize("kind", [EventKind.MESSAGE, EventKind.MEDIA], ids=["text", "long-text file"])
async def test_a_correction_a_waiting_message_took_survives_a_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent: str,
    kind: EventKind,
) -> None:
    """A message edited while it waited is answered as edited by the process that replays it after a crash.

    The edit is settled when the message takes it, so only the message replays, and nothing once it is settled.
    A long text sent as a file and corrected to a short one replays as the text message it now is.
    """
    config = _two_agent_config(tmp_path)
    members = (ROUTER_AGENT_NAME, "general", "research") if agent == ROUTER_AGENT_NAME else ("general",)
    room = _room_with_members(config, *members)
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("general")),
    )
    original: nio.Event = _text_event("June.", event_id="$question:localhost", thread_id=_THREAD_ROOT)
    file = b""
    if kind is EventKind.MEDIA:
        long_text = {**original.source["content"], "body": "June. " + "Details. " * 8_000}
        content, file = await _route_with_file(long_text)
        original = nio.Event.parse_event({**original.source, "content": content})
    edit = _text_event("* July, not June.", event_id="$correction:localhost", origin_server_ts=1_000_001)
    edit.source["content"]["m.new_content"] = {"body": "July, not June.", "msgtype": "m.text"}
    edit.source["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": original.event_id}
    key = CoalescingKey(_ROOM_ID, _THREAD_ROOT, RequesterCoalescingOwner(_SENDER))

    def process(name: str) -> tuple[_Harness, JournalDispatcher]:
        harness = _build_harness(config, tmp_path / name, agent_name=agent)
        dispatcher = _obligation_runner(
            harness,
            tracking_path=tmp_path / "journal",
            matrix_user_id=_entity_user_id(config, agent),
            entity_name=agent,
            room=room,
        )
        _replace_harness_deps(harness, interactive_questions=dispatcher.store)
        harness.runtime.client.download = AsyncMock(return_value=MagicMock(spec=nio.DownloadResponse, body=file))
        return harness, dispatcher

    crashed, journal = process("crashed")
    with patch.object(crashed.ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0)):
        await admit_dispatch_event(journal, room, original, kind, EventClass.ACTIONABLE)
        await journal.drain_once()

        async def queued() -> None:
            while not crashed.gate._queued_pending_events(key):  # noqa: ASYNC110
                await asyncio.sleep(0.001)

        await asyncio.wait_for(queued(), timeout=5)
        await admit_dispatch_event(journal, room, edit, EventKind.MESSAGE, EventClass.ACTIONABLE)
        await journal.drain_once()
        assert await journal.store.unsettled_event_ids() == {original.event_id}

        # The process dies with the message still waiting: another one replays the journal.
        restarted, replay = process("restarted")
        await replay.drain_once()
        await restarted.gate.drain_all()
        await restarted.runner.settle_inbox_responses()

        answered = [route["body"] for route in restarted.gateway.routes] + [
            request.prompt for request in restarted.runner.requests
        ]
        assert answered == ["July, not June."]
        # The replayed message still says which edit its text is, so its route does too.
        assert [route[content_keys.ROUTE_REVISION_KEY] for route in restarted.gateway.routes] == [
            [1_000_001, edit.event_id] for _ in restarted.gateway.routes
        ]

        await replay.settle_intentionally_ignored_turn_sources((original.event_id,))
        idle, settled = process("idle")
        await settled.drain_once()
        await idle.gate.drain_all()
        assert idle.gateway.routes == []
        assert idle.runner.requests == []
        await crashed.gate.drain_all()


@pytest.mark.asyncio
async def test_a_steward_routes_a_message_as_its_sender_edited_it_while_it_waited(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A message edited while it waited is routed as edited, whatever the length of the correction."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("general")),
    )
    original = _text_event("June.", event_id="$question:localhost", thread_id=_THREAD_ROOT)
    corrected = "July, not June. " + "x" * content_keys.ROUTE_VOICE_TRANSCRIPTS_LIMIT
    edit = _text_event(f"* {corrected}", event_id="$correction:localhost", origin_server_ts=1_000_001)
    edit.source["content"]["m.new_content"] = {"body": corrected, "msgtype": "m.text"}
    edit.source["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": original.event_id}
    key = CoalescingKey(_ROOM_ID, _THREAD_ROOT, RequesterCoalescingOwner(_SENDER))

    with patch.object(harness.ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0)):
        await harness.ingress.handle_text_event(room, original)

        async def queued() -> None:
            while not harness.gate._queued_pending_events(key):  # noqa: ASYNC110
                await asyncio.sleep(0.001)

        await asyncio.wait_for(queued(), timeout=5)
        await harness.ingress.handle_text_event(room, edit)
        await harness.gate.drain_all()

    [route] = harness.gateway.routes
    assert route[content_keys.ROUTE_EVENT_TYPE]["event_ids"] == [original.event_id]
    assert route["body"] == corrected
    # The route says which edit its text is, so its responder takes no older one of its own for a correction.
    assert route[content_keys.ROUTE_REVISION_KEY] == [1_000_001, edit.event_id]


@pytest.mark.asyncio
async def test_a_candidate_steward_that_only_routes_a_sender_routes_their_queued_batch_as_edited(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A candidate steward that may route a sender but not answer them still applies their edit to a queued batch."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path, agent_name="general")
    harness.runtime.orchestrator.steward = "general"
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    monkeypatch.setattr(harness.policy, "can_reply_to_sender_in_room", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("research")),
    )
    first = _text_event("Book a table for June.", event_id="$first:localhost", thread_id=_THREAD_ROOT)
    second = _text_event("For four people.", event_id="$second:localhost", thread_id=_THREAD_ROOT)
    edit = _text_event("* Book a table for July.", event_id="$correction:localhost", origin_server_ts=1_000_002)
    edit.source["content"]["m.new_content"] = {"body": "Book a table for July.", "msgtype": "m.text"}
    edit.source["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": first.event_id}
    key = CoalescingKey(_ROOM_ID, _THREAD_ROOT, RequesterCoalescingOwner(_SENDER))

    with patch.object(harness.ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0)):
        await harness.ingress.handle_text_event(room, first)
        await harness.ingress.handle_text_event(room, second)

        async def queued() -> None:
            while len(harness.gate._queued_pending_events(key)) < 2:  # noqa: ASYNC110
                await asyncio.sleep(0.001)

        await asyncio.wait_for(queued(), timeout=5)
        await harness.ingress.handle_text_event(room, edit)
        await harness.gate.drain_all()

    [route] = harness.gateway.routes
    assert route[content_keys.ROUTE_EVENT_TYPE]["event_ids"] == [first.event_id, second.event_id]
    assert "July" in route["body"]
    assert "June" not in route["body"]
    # The edit reaches no regeneration: this steward answers nothing of this sender's.
    assert edit.event_id not in {event_id for sources in harness.ignored_dispatch_sources for event_id in sources}


@pytest.mark.asyncio
async def test_a_long_correction_read_after_a_restart_still_names_its_edit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A waiting message's journal row says which edit it took, and reading that edit's file later keeps it.

    The correction's file could not be read when it arrived, so the row holds its preview and the process that
    replays it reads the file: the route it sends still names the edit, or its responder would take an older one
    of its own for a newer text.
    """
    config = _two_agent_config(tmp_path)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("general")),
    )
    original = _text_event("June.", event_id="$question:localhost", thread_id=_THREAD_ROOT)
    corrected = "July, not June. " + "Details. " * 8_000
    preview, file = await _route_with_file({"msgtype": "m.text", "body": corrected})
    edit = _text_event("* July, not June.", event_id="$correction:localhost", origin_server_ts=1_000_001)
    edit.source["content"]["m.new_content"] = preview
    edit.source["content"]["m.relates_to"] = {"rel_type": "m.replace", "event_id": original.event_id}
    key = CoalescingKey(_ROOM_ID, _THREAD_ROOT, RequesterCoalescingOwner(_SENDER))

    def process(name: str, download: object) -> tuple[_Harness, JournalDispatcher]:
        harness = _build_harness(config, tmp_path / name, agent_name=ROUTER_AGENT_NAME)
        dispatcher = _obligation_runner(
            harness,
            tracking_path=tmp_path / "journal",
            matrix_user_id=_entity_user_id(config, ROUTER_AGENT_NAME),
            entity_name=ROUTER_AGENT_NAME,
            room=room,
        )
        _replace_harness_deps(harness, interactive_questions=dispatcher.store)
        harness.runtime.client.download = AsyncMock(return_value=download)
        return harness, dispatcher

    crashed, journal = process("crashed", nio.DownloadError("The file is not there yet"))
    with patch.object(crashed.ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0)):
        await admit_dispatch_event(journal, room, original, EventKind.MESSAGE, EventClass.ACTIONABLE)
        await journal.drain_once()

        async def queued() -> None:
            while not crashed.gate._queued_pending_events(key):  # noqa: ASYNC110
                await asyncio.sleep(0.001)

        await asyncio.wait_for(queued(), timeout=5)
        await admit_dispatch_event(journal, room, edit, EventKind.MESSAGE, EventClass.ACTIONABLE)
        await journal.drain_once()
        assert await journal.store.unsettled_event_ids() == {original.event_id}

        restarted, replay = process("restarted", MagicMock(spec=nio.DownloadResponse, body=file))
        await replay.drain_once()
        await restarted.gate.drain_all()

        [route] = restarted.gateway.routes
        assert route["body"] == corrected
        assert route[content_keys.ROUTE_REVISION_KEY] == [1_000_001, edit.event_id]
        await crashed.gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("filed", [False, True], ids=["text", "long-text file"])
async def test_a_sender_cannot_say_which_edit_its_own_message_is(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filed: bool,
) -> None:
    """A pair its sender wrote into a message names no edit to its route, so the genuine edit still outranks it.

    Written far in the future, it would hide the edit that lands while the steward selects from the responder,
    which answers a lone routed message as edited only past the edit its route names.
    """
    config = _two_agent_config(tmp_path)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("general")),
    )
    steward = _build_harness(config, tmp_path / "steward", agent_name=ROUTER_AGENT_NAME)
    journal = _obligation_runner(
        steward,
        tracking_path=tmp_path / "journal",
        matrix_user_id=_entity_user_id(config, ROUTER_AGENT_NAME),
        entity_name=ROUTER_AGENT_NAME,
        room=room,
    )
    _replace_harness_deps(steward, interactive_questions=journal.store)
    forged: nio.Event = _text_event("June.", event_id="$question:localhost", thread_id=_THREAD_ROOT)
    forged.source["content"][content_keys.ROUTE_REVISION_KEY] = [9_007_199_254_740_991, "$future"]
    body, kind = "June.", EventKind.MESSAGE
    if filed:
        # A long text's file holds everything its sender wrote, the pair too, and stands in for the event's content.
        body, kind = "June. " + "Details. " * 8_000, EventKind.MEDIA
        content, file = await _route_with_file({**forged.source["content"], "body": body})
        assert content_keys.ROUTE_REVISION_KEY.encode() in file
        forged = nio.Event.parse_event({**forged.source, "content": content})
        steward.runtime.client.download = AsyncMock(return_value=MagicMock(spec=nio.DownloadResponse, body=file))

    await admit_dispatch_event(journal, room, forged, kind, EventClass.ACTIONABLE)
    await journal.drain_once()
    await steward.gate.drain_all()

    [route] = steward.gateway.routes
    assert route["body"] == body
    assert content_keys.ROUTE_REVISION_KEY not in route
    responder = _build_harness(config, tmp_path / "responder")
    await responder.deliver(room, _route_as_delivered(config, route, steward=ROUTER_AGENT_NAME))
    [request] = responder.runner.requests
    # No edit is named, so any whole edit of the sender's in the responder's thread is answered
    # (``test_a_lone_routed_message_is_answered_as_its_sender_last_edited_it[edited]``).
    assert request.payload_preparation.routed_revision is None


@pytest.mark.asyncio
async def test_a_route_without_a_prompt_starts_no_turn(tmp_path: Path) -> None:
    """A responder makes no prompt of its own from the messages a route names: a route without one answers nothing."""
    config = _two_agent_config(tmp_path)
    question = make_visible_message(sender=_SENDER, body="Which release is next?", event_id="$question:localhost")
    harness = _build_harness(config, tmp_path, thread_history=thread_history_result([question], is_full_history=True))
    room = _room_with_members(config, "general", "research")
    readable = nio.RoomGetEventResponse()
    readable.event = _text_event("Which release is next?", event_id="$question:localhost")
    harness.runtime.client.room_get_event = AsyncMock(return_value=readable)

    await harness.deliver(room, _route_message(config, steward="research", thread_id="$question:localhost", body=None))

    assert harness.runner.requests == []
    assert harness.ignored_dispatch_sources == []
    harness.runtime.client.room_get_event.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_route_runs_nothing_in_an_agent_it_does_not_name(tmp_path: Path) -> None:
    """Every agent ran its hooks for the person's message, so only the responder a route names runs any for it."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path, agent_name="research")
    room = _room_with_members(config, "general", "research", ROUTER_AGENT_NAME)
    observed: list[str] = []

    @hook(EVENT_MESSAGE_RECEIVED)
    async def observe(context: MessageReceivedContext) -> None:
        observed.append(context.envelope.body)

    plugin = SimpleNamespace(
        name="observer",
        discovered_hooks=(observe,),
        discovered_automations=(),
        entry_config=PluginEntryConfig(path="./plugins/observer"),
        plugin_order=0,
    )
    hooks = HookRegistryState(HookRegistry.from_plugins([cast("Any", plugin)]))
    harness.dispatcher.deps.ingress_hook_runner.hook_context.hook_registry_state = hooks.lifetime("research")

    await harness.deliver(room, _route_message(config, steward=ROUTER_AGENT_NAME, entity="general"))

    assert observed == []
    assert harness.runner.requests == []


@pytest.mark.asyncio
async def test_a_steward_still_routes_a_root_after_answering_a_follow_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later reply from the steward does not discharge an earlier prompt it owes to another responder."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    assert isinstance(harness.runtime.orchestrator, ReadyRuntime)
    harness.runtime.orchestrator.steward = "general"
    room = _room_with_members(config, "general", "research")
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("research")),
    )
    root = _text_event("Who can help with this?", event_id=_THREAD_ROOT)
    follow_up = _text_event(
        "Question for the steward",
        event_id="$follow-up:localhost",
        thread_id=root.event_id,
        origin_server_ts=2_000_000,
    )
    follow_up.source["content"]["m.mentions"] = {"user_ids": [_entity_user_id(config, "general")]}
    # The original handoff did not go through: the root is still pending when the follow-up is answered.
    await _admit_prompt(harness, room, root)
    await _admit_prompt(harness, room, follow_up)
    await _answer_prompt(harness, follow_up, thread_id=root.event_id)

    await harness.deliver(room, root)

    [content] = harness.gateway.routes
    route = content[content_keys.ROUTE_EVENT_TYPE]
    assert route["entity"] == _entity_user_id(config, "research")
    assert route["event_ids"] == [root.event_id]
    assert route["thread_id"] == root.event_id
    assert not harness.runner.requests


@pytest.mark.asyncio
async def test_a_steward_routes_the_prompt_it_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A route carries its steward's prompt for the turn, the batch as the steward coalesced it, whatever its size."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("general")),
    )
    large = "x" * (content_keys.ROUTE_VOICE_TRANSCRIPTS_LIMIT + 1)

    await harness.deliver(room, _text_event("What day did I say?", event_id="$a:localhost"))
    await harness.deliver(room, _text_event(large, event_id="$b:localhost", origin_server_ts=1_000_001))

    carried, oversize = harness.gateway.routes
    turn = harness.gate_batches[0]
    assert carried["body"] == turn.event.body == "What day did I say?"
    assert carried[content_keys.ROUTE_PROMPT_STRUCTURED_KEY] is turn.current_prompt_is_structured
    # No edit made this text, so the route names none.
    assert content_keys.ROUTE_REVISION_KEY not in carried
    assert oversize["body"] == large


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", [MidTurnMode.QUEUE, MidTurnMode.STEER, MidTurnMode.AUTO])
async def test_route_carries_the_prepared_batch_mid_turn_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: MidTurnMode,
) -> None:
    """A remote responder sees the batch's merged Queue/Steer mode, not just its last message's mode."""
    config = _two_agent_config(tmp_path)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    steward = _build_harness(config, tmp_path / "steward", agent_name=ROUTER_AGENT_NAME)
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("general")),
    )
    first = _text_event("Check this", event_id="$first:localhost", thread_id=_THREAD_ROOT)
    last = _text_event("and that", event_id="$last:localhost", thread_id=_THREAD_ROOT, origin_server_ts=1_000_001)
    first.source["content"][constants.MID_TURN_MODE_KEY] = mode.value
    last.source["content"][constants.MID_TURN_MODE_KEY] = MidTurnMode.QUEUE.value
    turn = build_prepared_turn(
        requester_coalescing_key(room.room_id, _THREAD_ROOT, _SENDER),
        [make_pending_event(event, room, source_kind=MESSAGE_SOURCE_KIND) for event in (first, last)],
        queues_other_run=nothing_else_queued,
    )
    await steward.dispatcher.handle_prepared_turn(turn)
    [content] = steward.gateway.routes
    assert content[content_keys.ROUTE_EVENT_TYPE]["event_ids"] == [first.event_id, last.event_id]
    expected_marker = mode.value if mode is not MidTurnMode.AUTO else None
    assert content.get(constants.MID_TURN_MODE_KEY) == expected_marker
    route = _route_as_delivered(config, content, steward=ROUTER_AGENT_NAME)
    assert route.source["content"].get(constants.MID_TURN_MODE_KEY) == expected_marker

    responder = _build_harness(config, tmp_path / "responder")
    await responder.deliver(room, route)
    [request] = responder.runner.requests
    assert request.mid_turn_mode is mode


@pytest.mark.asyncio
@pytest.mark.parametrize("msgtype", ["m.image", "m.file"])
async def test_an_upload_with_a_long_caption_is_routed_and_answered_whole(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    msgtype: str,
) -> None:
    """A route's prompt does not depend on the kinds of the messages it names: an upload beside a long text starts."""
    config = _two_agent_config(tmp_path)
    steward = _build_harness(config, tmp_path / "steward", agent_name=ROUTER_AGENT_NAME, debounce_seconds=1.0)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research")
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("general")),
    )
    upload = _thread_upload_event(msgtype, event_id="$upload:localhost", origin_server_ts=1_000_000)
    caption = "What does this show? " + "x" * content_keys.ROUTE_VOICE_TRANSCRIPTS_LIMIT
    text = _text_event(caption, event_id="$caption:localhost", thread_id=_THREAD_ROOT, origin_server_ts=1_000_001)

    await steward.ingress.handle_media_event(room, upload)
    await steward.deliver(room, text)

    [route] = steward.gateway.routes
    assert route[content_keys.ROUTE_EVENT_TYPE]["event_ids"] == [upload.event_id, text.event_id]
    assert route[content_keys.ROUTE_EVENT_TYPE]["has_media"] is True
    assert caption in route["body"]

    responder = _build_harness(config, tmp_path / "responder")
    responder.runtime.client.room_get_event = AsyncMock(return_value=nio.RoomGetEventError("unreadable"))
    await responder.deliver(room, _route_as_delivered(config, route, steward=ROUTER_AGENT_NAME))

    [request] = responder.runner.requests
    assert request.prompt == route["body"]
    recorded = await responder.turn_store.get_turn_record(request.response_envelope.source_event_id)
    assert recorded is not None
    assert recorded.has_media is True
    responder.runtime.client.room_get_event.assert_not_awaited()


@pytest.mark.parametrize("modality", ["voice-transcript", "raw-fallback", "retained-audio"])
@pytest.mark.asyncio
async def test_a_routed_responder_never_certifies_a_voice_message(tmp_path: Path, modality: str) -> None:
    """Even an authenticated route with plain-looking text may represent an audio original."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")
    audio = _thread_upload_event("m.audio", event_id="$question:localhost", origin_server_ts=1_000_000)
    await _admit_prompt(harness, room, audio, kind=EventKind.MEDIA)
    prompt = "Which release is next?"
    content = _route_content(config, thread_id=_THREAD_ROOT, body=prompt)
    if modality == "voice-transcript":
        content[content_keys.ROUTE_VOICE_TRANSCRIPTS_KEY] = {audio.event_id: prompt}
        content[constants.VOICE_TRANSCRIPT_KEY] = True
    elif modality == "raw-fallback":
        content[constants.VOICE_RAW_AUDIO_FALLBACK_KEY] = True
    await harness.deliver(room, _route_as_delivered(config, content, steward="research"))

    [request] = harness.runner.requests
    assert request.prompt == prompt
    assert (await _prepare_response_request(harness, request)).eligible_prompts == ()


@pytest.mark.asyncio
async def test_a_responder_that_answers_in_the_room_runs_with_the_text_its_route_carries(tmp_path: Path) -> None:
    """An agent in room mode reads no conversation, so it answers the person's text its route brings."""
    config = _single_agent_config(tmp_path, "room")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    route = _route_as_delivered(
        config,
        {
            content_keys.ROUTE_EVENT_TYPE: {
                "entity": _entity_user_id(config, "general"),
                "event_ids": ["$question:localhost"],
            },
            constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
            constants.ORIGINAL_SENDER_KEY: _SENDER,
            "body": "What changed today?",
        },
        steward=ROUTER_AGENT_NAME,
    )

    await harness.deliver(room, route)

    [request] = harness.runner.requests
    assert request.prompt == "What changed today?"
    assert request.user_id == _SENDER
    assert request.response_envelope.target.resolved_thread_id is None
    assert request.response_envelope.target.reply_to_event_id == "$question:localhost"


@pytest.mark.asyncio
@pytest.mark.parametrize("steward", [ROUTER_AGENT_NAME, "general"])
async def test_a_route_to_another_responder_leaves_this_one_silent(tmp_path: Path, steward: str) -> None:
    """Every bot in the room receives the route, the steward that sent it too; only the one it names answers."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research", ROUTER_AGENT_NAME)

    await harness.deliver(room, _route_message(config, steward=steward, entity="research"))

    assert harness.runner.requests == []


@pytest.mark.asyncio
async def test_a_persons_message_cannot_pose_as_a_route(tmp_path: Path) -> None:
    """Route content in a message from an account MindRoom does not manage is read as that person's own message."""
    config = _single_agent_config(tmp_path, "thread")
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "hello",
                "msgtype": "m.text",
                content_keys.ROUTE_EVENT_TYPE: {"entity": _entity_user_id(config, "general"), "event_ids": ["$other"]},
                constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                constants.ORIGINAL_SENDER_KEY: "@victim:localhost",
            },
            "event_id": _EVENT_ID,
            "sender": _SENDER,
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.user_id == _SENDER
    assert request.response_envelope.origin.intent is TurnIntent.USER_MESSAGE
    assert request.response_envelope.target.reply_to_event_id == _EVENT_ID


@pytest.mark.asyncio
@pytest.mark.parametrize(("original_sender", "relay_context"), [(_SENDER, True), ("@telegram:localhost", False)])
async def test_old_router_relay_event_still_answers_from_relay_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original_sender: str,
    relay_context: bool,
) -> None:
    """A visible router relay already in the room is still answered by the agent it mentions, for its original sender.

    A human's relayed message reads the context the relay names; a bot account's relay reads the conversation.
    """
    config = bind_runtime_paths(
        Config(agents={"general": AgentConfig(display_name="General")}, bot_accounts=["@telegram:localhost"]),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", ROUTER_AGENT_NAME)
    resolver = harness.ingress.deps.resolver
    trusted_context = AsyncMock(wraps=resolver.extract_trusted_router_relay_context)
    monkeypatch.setattr(resolver, "extract_trusted_router_relay_context", trusted_context)
    event = nio.RoomMessageText.from_dict(
        {
            "content": {
                "body": "@general could you help with this?",
                "msgtype": "m.text",
                "m.mentions": {"user_ids": [_entity_user_id(config, "general")]},
                constants.SOURCE_KIND_KEY: TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
                constants.ORIGINAL_SENDER_KEY: original_sender,
            },
            "event_id": "$router-relay:localhost",
            "sender": _entity_user_id(config, ROUTER_AGENT_NAME),
            "origin_server_ts": 1_000_000,
            "room_id": _ROOM_ID,
            "type": "m.room.message",
        },
    )

    await harness.deliver(room, event)

    assert len(harness.runner.requests) == 1
    request = harness.runner.requests[0]
    assert request.user_id == original_sender
    # The relay is a visible message, so the answer replies to it as before.
    assert request.response_envelope.target.reply_to_event_id == "$router-relay:localhost"
    assert trusted_context.await_count == (1 if relay_context else 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("anchor", "named"),
    [
        ("$second:localhost", ["$first:localhost", "$second:localhost"]),
        # An upload routed with its caption is answered at the upload, which the route then names last.
        ("$first:localhost", ["$second:localhost", "$first:localhost"]),
    ],
)
async def test_a_route_names_every_message_of_the_batch_it_routes(
    config: Config,
    tmp_path: Path,
    anchor: str,
    named: list[str],
) -> None:
    """A steward that routes a batch of a person's messages names them all, the one the answer replies to last."""
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general")
    event = _text_event("and this too", event_id=anchor)
    event.source["content"][content_keys.ROUTE_REVISION_KEY] = [1_000_001, "$edit"]

    await execute_router_relay(
        harness.dispatcher.deps,
        room,
        event,
        (),
        requester_user_id=_SENDER,
        restrictions=TurnRestrictions(),
        handled_turn=TurnRecord.create(["$first:localhost", "$second:localhost"], completed=False),
    )

    [route] = harness.gateway.routes
    assert route[content_keys.ROUTE_EVENT_TYPE]["event_ids"] == named
    assert content_keys.ROUTE_REVISION_KEY not in route


@pytest.mark.asyncio
async def test_a_steward_routes_an_event_without_content_with_no_revision(config: Config, tmp_path: Path) -> None:
    """An event with no content took no edit while it waited, so its route names none."""
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general")
    event = PreparedIngress(sender=_SENDER, event_id="$question:localhost", body="who can help?", source={})

    await execute_router_relay(
        harness.dispatcher.deps,
        room,
        event,
        (),
        requester_user_id=_SENDER,
        restrictions=TurnRestrictions(),
    )

    [route] = harness.gateway.routes
    assert route["body"] == "who can help?"
    assert content_keys.ROUTE_REVISION_KEY not in route


@pytest.mark.asyncio
async def test_a_routed_batch_links_every_message_it_names_to_its_answer(tmp_path: Path) -> None:
    """The responder answers the last message a route names, and a deletion of any of them finds the answer."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research", ROUTER_AGENT_NAME)
    first, question, route_id = "$first:localhost", "$question:localhost", "$route:localhost"
    route = _route_message(config, steward=ROUTER_AGENT_NAME, event_id=route_id, event_ids=(first, question))

    await harness.deliver(room, route)

    [request] = harness.runner.requests
    assert request.response_envelope.target.reply_to_event_id == question
    assert request.sources.logical_source_event_ids == (route_id,)
    assert set(request.sources.discovery_event_ids) == {first, question}
    # A stored run names both messages, so deleting either removes it from the history.
    assert request.matrix_run_metadata is not None
    assert set(request.matrix_run_metadata[run_metadata_keys.MATRIX_TURN_DISCOVERY_EVENT_IDS_METADATA_KEY]) == {
        first,
        question,
    }
    for original in (first, question):
        record = await harness.turn_store.get_turn_record(original)
        assert record is not None
        assert record.source_event_ids == (route_id,)

    # A deletion of the earlier message deletes the route's source, as a deletion of the last one does.
    await _redact(harness, first, _ROOM_ID)
    assert await harness.turn_store.deleted_sources(record) == frozenset({route_id})


@pytest.mark.asyncio
async def test_a_second_route_of_an_answered_message_is_not_answered_again(tmp_path: Path) -> None:
    """A steward that crashed before recording its route sends it again; the responder answers the person once."""
    config = _two_agent_config(tmp_path)
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research", ROUTER_AGENT_NAME)

    await harness.deliver(room, _route_message(config, steward=ROUTER_AGENT_NAME))
    await harness.deliver(room, _route_message(config, steward=ROUTER_AGENT_NAME, event_id="$route-again:localhost"))

    assert len(harness.runner.requests) == 1


def test_carried_media_content_preserves_mid_turn_mode() -> None:
    """Rebuilt media and voice events keep io.mindroom.mid_turn when present and omit it when absent."""
    with_mode = _thread_upload_event("m.audio", event_id="$voice-steer:localhost", origin_server_ts=1_000_000)
    assert isinstance(with_mode, nio.RoomMessageAudio)
    with_mode.source["content"][constants.MID_TURN_MODE_KEY] = "steer"
    assert carried_media_content(with_mode)[constants.MID_TURN_MODE_KEY] == "steer"

    without_mode = _thread_upload_event("m.audio", event_id="$voice-auto:localhost", origin_server_ts=1_000_001)
    assert isinstance(without_mode, nio.RoomMessageAudio)
    assert constants.MID_TURN_MODE_KEY not in carried_media_content(without_mode)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode_value", "expected_mode", "replayed_checkpoint"),
    [
        ("steer", MidTurnMode.STEER, False),
        ("queue", MidTurnMode.QUEUE, False),
        ("steer", MidTurnMode.STEER, True),
    ],
    ids=["voice-steer", "voice-queue", "voice-steer-checkpoint-replay"],
)
async def test_voice_ingress_honors_mid_turn_steer_and_queue(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode_value: str,
    expected_mode: MidTurnMode,
    *,
    replayed_checkpoint: bool,
) -> None:
    """VoiceIngress forwards io.mindroom.mid_turn into waiting notices and dispatches with the preserved mode."""
    harness = _build_harness(config, tmp_path)
    lifecycle = ResponseLifecycleCoordinator()
    harness.runner.lifecycle_coordinator = lifecycle  # type: ignore[assignment]
    room = _room_with_members(config, "general")
    active_target = MessageTarget.resolve(_ROOM_ID, _THREAD_ROOT, "$active:localhost")
    queue = lifecycle._conversation_for(active_target)
    queue.begin_response_turn()
    queue.bind_active_requester(_SENDER)

    event = _thread_upload_event("m.audio", event_id=f"$voice-{mode_value}:localhost", origin_server_ts=1_000_000)
    event.source["content"][constants.MID_TURN_MODE_KEY] = mode_value
    rebuilt_content = {
        "msgtype": "m.text",
        "body": "🎤 switch to the short summary",
        constants.SOURCE_KIND_KEY: VOICE_SOURCE_KIND,
        constants.ORIGINAL_SENDER_KEY: _SENDER,
        constants.VOICE_TRANSCRIPT_KEY: True,
        **carried_media_content(event),
    }
    if replayed_checkpoint:
        # Even a checkpoint saved before this fix still honors mode from event.source at voice ingress.
        checkpoint_content = {k: v for k, v in rebuilt_content.items() if k != constants.MID_TURN_MODE_KEY}
        await harness.turn_store.record_prepared_voice(
            _ROOM_ID,
            event.event_id,
            PreparedVoiceSource.from_content(
                rebuilt_content["body"],
                checkpoint_content,
                thread_id=_THREAD_ROOT,
                coalescing_thread_id=_THREAD_ROOT,
            ),
        )
    else:
        transcript = PreparedIngress(
            sender=_SENDER,
            event_id=event.event_id,
            body=rebuilt_content["body"],
            source={**event.source, "content": rebuilt_content},
            payload_trusted=True,
        )
        monkeypatch.setattr(
            InboundTurnNormalizer,
            "prepare_voice_event",
            AsyncMock(return_value=_VoiceNormalizationResult(event=transcript)),
        )

    observed: dict[str, object] = {}
    original_handle = harness.dispatcher.handle_prepared_turn

    async def capture_then_handle(batch: PreparedTurn) -> None:
        # Snapshot the waiting notice VoiceIngress reserved before dispatch consumes it.
        observed["pending"] = queue.pending_message_snapshot()
        observed["steers"] = queue.requester_steer_snapshot()
        observed["interrupting"] = queue.interrupting_snapshot()
        observed["queued"] = queue.queued_snapshot()
        queue.bind_active_requester(None)
        queue.finish_response_turn()
        await original_handle(batch)

    monkeypatch.setattr(harness.dispatcher, "handle_prepared_turn", capture_then_handle)
    await harness.ingress.handle_media_event(room, event)
    await harness.gate.drain_all()

    [pending] = observed["pending"]
    assert pending.event_id == event.event_id
    assert pending.mode is expected_mode
    if expected_mode is MidTurnMode.STEER:
        assert [m.event_id for m in observed["steers"]] == [event.event_id]
        assert [m.event_id for m in observed["interrupting"]] == [event.event_id]
        assert observed["queued"] == ()
    else:
        assert observed["steers"] == ()
        assert observed["interrupting"] == ()
        assert [m.event_id for m in observed["queued"]] == [event.event_id]
    [request] = harness.runner.requests
    if not replayed_checkpoint:
        assert request.mid_turn_mode is expected_mode


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("marker", "expected_submission_id"),
    [({"id": "sub-1", "more": False}, "sub-1"), (None, None), ({"id": "", "more": False}, None)],
)
async def test_voice_ingress_forwards_submission_id_to_lane_slot(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    marker: object,
    expected_submission_id: str | None,
) -> None:
    """Voice media admission preserves the raw audio event's submission ID on the lane slot and its delivery."""
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general")
    event = _thread_upload_event("m.audio", event_id="$voice-sub:localhost", origin_server_ts=1_000_000)
    if marker is not None:
        event.source["content"][constants.SUBMISSION_CONTENT_KEY] = marker
    release = asyncio.Event()
    transcript = PreparedIngress(sender=_SENDER, event_id=event.event_id, body="hi", source=event.source)

    async def delayed_prepare(*_args: object, **_kwargs: object) -> _VoiceNormalizationResult:
        await release.wait()
        return _VoiceNormalizationResult(event=transcript)

    monkeypatch.setattr(InboundTurnNormalizer, "prepare_voice_event", delayed_prepare)
    await harness.ingress.handle_media_event(room, event)

    [slot] = harness.gate.lanes.unsettled_slots()
    assert slot.submission_id == expected_submission_id
    assert slot.delivery is not None
    assert slot.delivery.source_event_id == event.event_id
    assert slot.delivery.submission_id == expected_submission_id
    release.set()
    await harness.gate.drain_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("local_owner", [True, False], ids=["local", "relayed"])
@pytest.mark.parametrize("team", [True, False], ids=["team", "solo"])
async def test_steward_routes_only_participants_and_answers_or_relays_with_exact_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    local_owner: bool,
    team: bool,
) -> None:
    """A solo or team route answers once, under its chosen owner and with the expected durable scope."""
    config = bind_runtime_paths(
        Config(agents={name: AgentConfig(display_name=name) for name in ("ops", "fin", "maya")}),
        test_runtime_paths(tmp_path / "runtime"),
    )
    names = ("ops", "fin")
    owner = "fin"
    steward = owner if local_owner else ROUTER_AGENT_NAME
    event = _text_event("What do you recommend?", thread_id=_THREAD_ROOT)
    history = thread_history_result(
        [
            make_visible_message(sender=_SENDER, body="Compare the sketches", event_id=_THREAD_ROOT),
            make_visible_message(sender=_entity_user_id(config, "ops"), body="Sketch one is simpler"),
            make_visible_message(sender=_entity_user_id(config, "fin"), body="Sketch two will cost less"),
            make_visible_message(sender=_SENDER, body=event.body, event_id=event.event_id),
        ],
        is_full_history=True,
    )
    room = _room_with_members(config, steward, *names, "maya")
    harness = _build_harness(config, tmp_path, agent_name=steward, thread_history=history)
    assert isinstance(harness.runtime.orchestrator, ReadyRuntime)
    harness.runtime.orchestrator.steward = steward
    harness.runner.answers = not (local_owner and team)
    judge = AsyncMock(return_value=ResponderSelection(team_members=names) if team else ResponderSelection(owner))
    monkeypatch.setattr("mindroom.router.relay.judge_thread_responder", judge)
    await harness.deliver(room, event)
    judge.assert_awaited_once()
    assert judge.await_args.args[:3] == (event.body, list(names), "fin")
    assert judge.await_args.kwargs["thread_id"] == _THREAD_ROOT
    assert all(msg.event_id != event.event_id for msg in judge.await_args.args[5])
    if local_owner:
        assert harness.gateway.routes == []
        responder = harness
        turn_id = event.event_id
    else:
        [content] = harness.gateway.routes
        route = content[content_keys.ROUTE_EVENT_TYPE]
        assert route["entity"] == _entity_user_id(config, owner)
        assert route.get("entities") == ([_entity_user_id(config, name) for name in names] if team else None)
        routed = _route_as_delivered(config, content, steward=steward)
        analysis = analyze_message_mentions(routed.source, None, config, runtime_paths_for(config), room=room)
        assert [member.full_id for member in analysis.mentioned_agents] == [
            _entity_user_id(config, name) for name in (names if team else (owner,))
        ]
        responder = _build_harness(config, tmp_path, agent_name=owner, thread_history=history)
        await responder.deliver(room, routed)
        other = _build_harness(config, tmp_path, agent_name="ops", thread_history=history)
        await other.deliver(room, routed)
        assert await other.turn_store.get_turn_record(routed.event_id) is None
        turn_id = routed.event_id
    record = await responder.turn_store.get_turn_record(turn_id)
    assert record is not None
    assert record.history_scope is not None
    assert record.history_scope.kind == ("team" if team else "agent")
    if local_owner and team:
        # The recording runner leaves the turn pending; its persisted scope is the only decision a replay needs.
        assert not record.completed
        resumed = await execute_router_relay(
            harness.dispatcher.deps,
            room,
            event,
            (),
            _THREAD_ROOT,
            requester_user_id=_SENDER,
            restrictions=TurnRestrictions(),
        )
        assert resumed is not None
        assert resumed.kind == "team"
        assert resumed.form_team is not None
        assert set(resumed.form_team.eligible_member_names) == set(names)
        judge.assert_awaited_once()


@pytest.mark.asyncio
async def test_steward_relay_keeps_the_thread_with_its_only_available_participant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If one participant drops out, the relay keeps the turn with the other, not a room bystander."""
    config = bind_runtime_paths(
        Config(agents={name: AgentConfig(display_name=name) for name in ("general", "research", "bystander")}),
        test_runtime_paths(tmp_path / "runtime"),
    )
    harness = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    assert isinstance(harness.runtime.orchestrator, ReadyRuntime)
    harness.runtime.orchestrator.unavailable.add("research")
    room = _room_with_members(config, ROUTER_AGENT_NAME, "general", "research", "bystander")
    history = [
        make_visible_message(body="Compare the sketches", event_id=_THREAD_ROOT),
        make_visible_message(sender=_entity_user_id(config, "general"), body="Sketch one is simpler"),
        make_visible_message(sender=_entity_user_id(config, "research"), body="Sketch two will cost less"),
    ]
    monkeypatch.setattr(
        "mindroom.router.relay.suggest_responder_for_message",
        AsyncMock(return_value=ResponderSelection("bystander")),
    )

    await execute_router_relay(
        harness.dispatcher.deps,
        room,
        _text_event("Why?", thread_id=_THREAD_ROOT),
        history,
        _THREAD_ROOT,
        requester_user_id=_SENDER,
        restrictions=TurnRestrictions(),
    )

    [content] = harness.gateway.routes
    assert content[content_keys.ROUTE_EVENT_TYPE]["entity"] == _entity_user_id(config, "general")


@pytest.mark.asyncio
async def test_ordinary_explicit_team_keeps_coordinate_fallback_despite_route_owner_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ordinary message cannot opt in to the routed team's collaboration fallback."""
    config = _two_agent_config(tmp_path)
    config.judgments["router"] = LLMJudgmentConfig(provider="llm", model="default")
    config.router.judgment = "router"
    install_model_providers(monkeypatch, {"default": ScriptedModel([answer('{"choice":null}')])})
    harness = _build_harness(config, tmp_path)
    room = _room_with_members(config, "general", "research")
    general_id = _entity_user_id(config, "general")
    event = _text_event("Review these sketches together")
    event.source["content"]["m.mentions"] = {"user_ids": [general_id, _entity_user_id(config, "research")]}
    event.source[content_keys.ROUTE_TEAM_OWNER_KEY] = general_id
    team_response = AsyncMock(wraps=harness.runner.generate_team_response_helper)
    monkeypatch.setattr(harness.runner, "generate_team_response_helper", team_response)

    await harness.deliver(room, event)

    [response] = team_response.await_args_list
    assert response.kwargs["team_mode"] == "coordinate"


@pytest.mark.parametrize(
    "members",
    [
        None,
        [""],
        ["@ops:localhost", 123],
        ["@ops:localhost"] * 2,
        ["@ops:localhost", "bad"],
        ["@ops:localhost", "@fin:localhost"],
    ],
)
def test_team_route_rejects_malformed_members(config: Config, members: object) -> None:
    """Malformed team mentions never normalize to a valid hidden route."""
    content = _route_content(config)
    content[content_keys.ROUTE_EVENT_TYPE]["entities"] = members
    with pytest.raises(TypeError, match="distinct Matrix user IDs"):
        _route_as_delivered(config, content, steward=ROUTER_AGENT_NAME)


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
@pytest.mark.parametrize("case", ["invited", "joined-before-delivery", "missing-source", "edited"])
async def test_routed_answer_reads_visible_absent_mentions_without_publishing_them(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    """A routed follow-up preserves off-room context, not targets, and rechecks membership before answering."""
    for name in ("visible", "hidden", "revised"):
        config.agents[name] = AgentConfig(display_name=name.title())
    for name in ("general", "research", "visible", "revised", ROUTER_AGENT_NAME):
        with_responder_access(config, name, users=[_SENDER])
    with_responder_access(config, "hidden", current_room_members=True)
    for name in ("general", "research", "visible"):
        config.agents[name].rooms = [_ROOM_ID]
    persist_entity_accounts(config, runtime_paths_for(config))
    room = _joined_room(config, "general", "research", ROUTER_AGENT_NAME, requester=_SENDER)
    visible, hidden = (_entity_user_id(config, name) for name in ("visible", "hidden"))
    room.add_member(visible, None, None, invited=True)
    router = _build_harness(config, tmp_path, agent_name=ROUTER_AGENT_NAME)
    assert isinstance(router.runtime.orchestrator, ReadyRuntime)
    router.runtime.orchestrator.steward = ROUTER_AGENT_NAME
    select = AsyncMock(return_value=ResponderSelection("general"))
    monkeypatch.setattr("mindroom.router.relay.suggest_responder_for_message", select)
    event = _text_event("@visible @hidden please take a look")

    await router.deliver(room, event)

    call = select.await_args
    assert call is not None
    assert [agent.full_id for agent in call.args[1]] == [
        _entity_user_id(config, name) for name in ("general", "research")
    ]
    [content] = router.gateway.routes
    assert "absent_mentions" not in content[content_keys.ROUTE_EVENT_TYPE]
    assert visible not in str(content)
    assert hidden not in str(content)
    routed = _route_as_delivered(config, content, steward=ROUTER_AGENT_NAME)
    if case == "joined-before-delivery":
        room.remove_member(visible)
        room.add_member(visible, None, None)
    receiver = _build_harness(config, tmp_path, agent_name="general")
    client = receiver.runtime.client
    assert isinstance(client, AsyncMock)
    if case == "edited":
        edit = _text_event("* @revised please check", event_id="$edit", origin_server_ts=1_000_002)
        edit.source["content"] |= {
            "m.relates_to": {"rel_type": "m.replace", "event_id": event.event_id},
            "m.new_content": {"msgtype": "m.text", "body": "@revised please check"},
        }
        event.source["unsigned"] = {"m.relations": {"m.replace": edit.source}}
    client.access_token = "test-token"  # noqa: S105
    client._send.return_value = (
        nio.RoomGetEventError("Deleted", "M_NOT_FOUND")
        if case == "missing-source"
        else RawRoomEventResponse.from_dict(event.source, room.room_id)
    )
    context = await receiver.ingress.deps.resolver.extract_dispatch_context(room, routed, thread_id=None)
    assert [agent.full_id for agent in context.all_mentioned_agents] == [_entity_user_id(config, "general")]
    await receiver.deliver(room, routed)

    [request] = receiver.runner.requests
    assert request.response_envelope.mentioned_agents == ("general",)
    prepared = await _prepare_response_request(receiver, request)
    expected = {"invited": "Visible", "edited": "Revised"}.get(case)
    assert [item.text for item in prepared.transient_enrichment_items] == (
        [f"{expected} was mentioned but is not in this room and cannot see this message."] if expected else []
    )
    if case == "edited":
        assert prepared.prompt == "@revised please check"


@pytest.mark.asyncio
@pytest.mark.parametrize("representation", ["metadata", "spoofed-skip", "html-pill", "plain-text"])
async def test_command_addressed_to_an_absent_agent_requires_a_pill(
    config: Config,
    tmp_path: Path,
    representation: str,
) -> None:
    """A bridged pill targets the command even off-room; bare text does not opt into command parsing."""
    harness = _build_harness(config, tmp_path)
    room = _joined_room(config, "general")
    event = _text_event("@Research !model")
    research = _entity_user_id(config, "research")
    if representation in {"metadata", "spoofed-skip"}:
        event.source["content"]["m.mentions"] = {"user_ids": [research]}
    if representation == "spoofed-skip":
        event.source["content"][constants.SKIP_MENTIONS_KEY] = True
    if representation == "html-pill":
        event.source["content"]["formatted_body"] = f'<a href="https://matrix.to/#/{research}">@Research</a> !model'
    facts = harness.ingress.deps.ingress.classify(event, room_id=room.room_id)
    assert (command_for(facts, event.body) is not None) is (representation != "plain-text")

    await harness.deliver(room, event)

    assert not harness.gateway.sent
    assert len(harness.runner.requests) == (representation == "plain-text")


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_hidden_team_mentions_do_not_change_the_live_queue_indicator(config: Config, tmp_path: Path) -> None:
    """Bob's Auto follow-up must look the same with a hidden or nonexistent agent while Alice gets an answer."""
    alice, bob = "@alice:localhost", "@bob:localhost"
    config.agents["dev"] = AgentConfig(display_name="Dev")
    config.agents["hidden"] = AgentConfig(display_name="Hidden")
    with_responder_access(config, "general", users=[alice, bob])
    with_responder_access(config, "dev", users=[bob])
    with_responder_access(config, "hidden", users=[alice])
    persist_entity_accounts(config, runtime_paths_for(config))
    harness = _build_harness(config, tmp_path, thread_history=_follow_up_history(config))
    room = _joined_room(config, "general", requester=bob)
    lifecycle = ResponseLifecycleCoordinator()
    harness.runner.lifecycle_coordinator = lifecycle  # type: ignore[assignment]
    target = MessageTarget.resolve(room.room_id, _THREAD_ROOT, "$active")
    queue = lifecycle._conversation_for(target)
    queue.begin_response_turn()
    queue.bind_active_requester(alice)

    try:
        with patch.object(harness.ingress, "_adaptive_text_debounce_seconds", AsyncMock(return_value=60.0)):
            for name in ("unknown", "hidden"):
                event = _text_event(
                    f"@dev @{name} compare these",
                    sender=bob,
                    event_id=f"${name}",
                    thread_id=_THREAD_ROOT,
                )
                facts = harness.ingress.deps.ingress.classify(event, room_id=room.room_id)
                assert harness.ingress._mentions_another_participant(room, event.source, facts) is None
                assert not await harness.dispatcher._for_another_participant(
                    room,
                    event.event_id,
                    {"content": event.source["content"]},
                    facts,
                )
                await harness.ingress.handle_text_event(room, event)

        assert [(message.event_id, message.mentions_nobody) for message in queue.pending_message_snapshot()] == [
            ("$unknown", True),
            ("$hidden", True),
        ]
        assert queue.pending_mid_turn_snapshot() == ()
    finally:
        queue.finish_response_turn()
        await harness.gate.drain_all()
        await harness.runner.settle_inbox_responses()


@pytest.mark.asyncio
@pytest.mark.usefixtures("enforce_turn_authorization")
async def test_off_room_team_request_does_not_merge_with_a_follow_up_to_me(config: Config, tmp_path: Path) -> None:
    """The running agent still answers a follow-up to itself separately from an off-room team request."""
    config.agents["dev"] = AgentConfig(display_name="Dev")
    for name in ("general", "dev", "research"):
        with_responder_access(config, name, users=[_SENDER])
    persist_entity_accounts(config, runtime_paths_for(config))
    harness = _build_harness(config, tmp_path, thread_history=_follow_up_history(config))
    room = _joined_room(config, "general")
    idle = asyncio.Event()
    batches: list[PreparedTurn] = []
    gate, _ = _follow_up_gate(harness, idle, batches, 2)
    key = active_follow_up_coalescing_key(room.room_id, _THREAD_ROOT)
    sources = (
        _text_event("@dev @research compare these", event_id="$team", thread_id=_THREAD_ROOT),
        _text_event(
            "@general answer this separately",
            event_id="$solo",
            thread_id=_THREAD_ROOT,
            origin_server_ts=1_000_001,
        ),
    )
    for event, other in zip(sources, (True, False), strict=True):
        facts = harness.ingress.deps.ingress.classify(event, room_id=room.room_id)
        pending = make_pending_event(event, room, source_kind=MESSAGE_SOURCE_KIND, active_follow_up=True, facts=facts)
        pending.event = replace(
            pending.event,
            for_another_participant=harness.ingress._mentions_another_participant(room, event.source, facts),
        )
        assert pending_event_addressing(pending) is other
        assert (
            await harness.dispatcher._for_another_participant(
                room,
                event.event_id,
                {"content": event.source["content"]},
                facts,
            )
            is other
        )
        await gate.admit(key, ready_result=ReadyPendingEvent(pending_event=pending))
    idle.set()
    await gate.drain_all()

    assert [batch.handled_turn.source_event_ids for batch in batches] == [("$team",), ("$solo",)]
    [request] = harness.runner.requests
    assert request.sources.logical_source_event_ids == ("$solo",)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["solo", "team", "mixed", "exact"])
async def test_a_batch_keeps_each_sources_mention_rules(config: Config, tmp_path: Path, case: str) -> None:
    """Later text and pills cannot erase earlier tags; exact metadata still overrides only its own body."""
    config.agents["dev"] = AgentConfig(display_name="Dev")
    persist_entity_accounts(config, runtime_paths_for(config))
    harness = _build_harness(config, tmp_path)
    room = _joined_room(config, "general", requester=_SENDER)
    first = _text_event("@dev @research compare these" if case == "team" else "@dev check this", event_id="$first")
    last = _text_event("use latest figures", event_id="$last", origin_server_ts=1_000_001)
    if case == "mixed":
        last.source["content"]["m.mentions"] = {"user_ids": [_entity_user_id(config, "general")]}
    elif case == "exact":
        first.source["content"][constants.EXACT_MENTIONS_KEY] = True
        first.source["content"]["m.mentions"] = {"user_ids": []}
    batch = build_prepared_turn(
        requester_coalescing_key(room.room_id, None, _SENDER),
        [make_pending_event(event, room, source_kind=MESSAGE_SOURCE_KIND) for event in (first, last)],
        queues_other_run=nothing_else_queued,
    )
    await harness.dispatcher.handle_prepared_turn(batch)
    await harness.runner.settle_inbox_responses()

    if case == "team":
        assert not harness.runner.requests
        [(_, rejection)] = harness.runner.fixed_replies
        assert "Team request" in rejection.text
        assert "'dev'" in rejection.text
    else:
        [request] = harness.runner.requests
        prepared = await _prepare_response_request(harness, request)
        assert [item.text for item in prepared.transient_enrichment_items] == (
            [] if case == "exact" else ["Dev was mentioned but is not in this room and cannot see this message."]
        )
