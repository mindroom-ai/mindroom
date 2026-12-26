"""Admit one inbound text or media event: from its Matrix callback to the coalescing gate."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

from mindroom.approval.card_actions import is_process_active_approval_card
from mindroom.approval.inbound import maybe_handle_tool_approval_reply
from mindroom.coalescing.batch import (
    CoalescingKey,
    PendingEvent,
    build_prepared_turn,
    requester_coalescing_key,
)
from mindroom.coalescing.ingress_lanes import ReceiptLaneKey
from mindroom.coalescing.ingress_ticket import IngressTicket
from mindroom.coalescing.policy import submission_marker_from_source
from mindroom.commands.parsing import CommandType, command_input
from mindroom.config.judgment_resolution import participation as agent_participation
from mindroom.constants import INTERACTIVE_ANSWER_TARGET_KEY
from mindroom.dispatch_callback_outcome import TurnDispatchOutcome
from mindroom.dispatch_handoff import (
    DispatchEvent,
    PreparedIngress,
    dispatch_prompt_for_event,
    prepare_media_ingress,
    room_level_context_event,
)
from mindroom.dispatch_recovery_context import turn_dispatch_recovery_active
from mindroom.dispatch_source import (
    EDIT_SOURCE_KIND,
    IMAGE_SOURCE_KIND,
    MEDIA_SOURCE_KIND,
    MESSAGE_SOURCE_KIND,
    TRUSTED_INTERNAL_RELAY_SOURCE_KIND,
    VOICE_SOURCE_KIND,
)
from mindroom.event_journal.models import SemanticConsumer, edited_source_content, queued_edit_id
from mindroom.hooks.ingress import hook_ingress_policy
from mindroom.inbound_turn_normalizer import (
    InboundTurnNormalizer,
    TextNormalizationRequest,
)
from mindroom.matrix.client_visible_messages import extract_visible_edit_body, resolve_visible_event_source
from mindroom.matrix.event_info import EventInfo, origin_server_ts_from_event_source
from mindroom.matrix.guarded_rooms import send_refused
from mindroom.matrix.journal_ingress import queued_revision_is_actionable
from mindroom.matrix.media import (
    FileMessageEvent,
    MatrixMediaEvent,
    is_audio_message_event,
    is_file_message_event,
    is_image_message_event,
    is_matrix_media_dispatch_event,
)
from mindroom.matrix.message_content import is_v2_sidecar_text_preview
from mindroom.matrix.room_membership import ensure_room_membership_synced
from mindroom.matrix.thread_membership import RelatedEventUnavailableError, ThreadMembershipLookupError
from mindroom.matrix.transport_progress import is_unfinished_reply
from mindroom.matrix_content_keys import ROUTE_REVISION_KEY, ROUTE_TEAM_OWNER_KEY
from mindroom.model_selection import model_selection_names_runtime, model_selection_targets_other_runtime
from mindroom.thread_utils import (
    analyze_message_mentions,
    mentions_another_participant,
)
from mindroom.timing import (
    attach_dispatch_pipeline_timing,
    create_dispatch_pipeline_timing,
    emit_elapsed_timing,
    event_timing_scope,
    get_dispatch_pipeline_timing,
)
from mindroom.turn_record import RevisionSnapshotChangedError, TurnRecord, canonicalize_turn_record
from mindroom.turns.facts import command_for, is_voice_echo, source_disposition_for
from mindroom.turns.queued_notice import mark_waiting_for_approval

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    import nio
    import structlog

    from mindroom.bot_runtime_view import BotRuntimeView
    from mindroom.coalescing.gate import CoalescingGate
    from mindroom.constants import RuntimePaths
    from mindroom.conversation_resolver import ConversationResolver
    from mindroom.delivery_gateway import DeliveryGateway
    from mindroom.event_journal.models import JournalEvent
    from mindroom.event_journal.store import PrincipalStore
    from mindroom.hooks.context import MessageEnvelope
    from mindroom.ingress_validation import IngressValidator
    from mindroom.matrix.identity import MatrixID
    from mindroom.response_runner import ResponseRunner
    from mindroom.turn_policy import TurnPolicy
    from mindroom.turn_store import TurnStore
    from mindroom.turns.dispatch import TurnDispatcher
    from mindroom.turns.facts import IngressFacts
    from mindroom.turns.interactive_selection import InteractiveSelections
    from mindroom.visible_response_reconciliation import VisibleResponseReconciler
    from mindroom.voice.ingress import VoiceIngress

__all__ = ["TurnIngress", "TurnIngressDeps"]


class _EditRegenerator(Protocol):
    """Minimal edit-regeneration surface needed by turn sequencing."""

    async def handle_message_edit(
        self,
        room: nio.MatrixRoom,
        event: nio.RoomMessageFormatted,
        event_info: EventInfo,
        facts: IngressFacts,
    ) -> bool | None:
        """Regenerate an edit and report any durable source handoff."""


def _media_source_kind(event: MatrixMediaEvent) -> str | None:
    """Return the source kind a media event's transport fixes; a long text sent as a file is text."""
    if is_audio_message_event(event):
        return VOICE_SOURCE_KIND
    if is_v2_sidecar_text_preview(event.source):
        return None
    return IMAGE_SOURCE_KIND if is_image_message_event(event) else MEDIA_SOURCE_KIND


def _submission_id_from_source(source: Mapping[str, Any]) -> str | None:
    """Return a valid composer submission ID from an ingress event source."""
    marker = submission_marker_from_source(source)
    return marker.submission_id if marker is not None else None


@dataclass(frozen=True)
class TurnIngressDeps:
    """Collaborators needed to admit inbound text and media events."""

    runtime: BotRuntimeView
    logger: structlog.stdlib.BoundLogger
    runtime_paths: RuntimePaths
    agent_name: str
    matrix_id: MatrixID
    interactive_questions: PrincipalStore
    resolver: ConversationResolver
    normalizer: InboundTurnNormalizer
    turn_policy: TurnPolicy
    response_runner: ResponseRunner
    delivery_gateway: DeliveryGateway
    turn_store: TurnStore
    coalescing_gate: CoalescingGate
    edit_regenerator: _EditRegenerator
    ingress: IngressValidator
    visible_responses: VisibleResponseReconciler
    dispatcher: TurnDispatcher
    selections: InteractiveSelections
    voice: VoiceIngress
    # The durable consumer the running journal event already claimed, and the claim of one before its effects.
    semantic_consumer: Callable[[], SemanticConsumer | None]
    claim_semantic_consumer: Callable[[SemanticConsumer], Awaitable[bool]]
    # Runs a personal-room onboarding command for its requester; True when the text was one.
    personal_room_command: Callable[[nio.MatrixRoom, nio.RoomMessageFormatted, str], Awaitable[bool]]


@dataclass
class TurnIngress:
    """Own one inbound text or media event from its Matrix callback to gate admission, or to a bypass dispatch."""

    deps: TurnIngressDeps

    def _client(self) -> nio.AsyncClient:
        client = self.deps.runtime.client
        if client is None:
            msg = "Matrix client is not ready for turn execution"
            raise RuntimeError(msg)
        return client

    def reserve_prompt_ingress_order(
        self,
        room: nio.MatrixRoom,
        requester_user_id: str,
        *,
        receipt_time: float | None = None,
        submission_id: str | None = None,
    ) -> IngressTicket:
        """Reserve receipt order for one prompt-like Matrix ingress item."""
        return IngressTicket(
            gate=self.deps.coalescing_gate,
            slot=self.deps.coalescing_gate.enter_lane(
                ReceiptLaneKey(room_id=room.room_id, sender_id=requester_user_id),
                receipt_time=receipt_time,
                submission_id=submission_id,
            ),
            turn_store=self.deps.turn_store,
        )

    def _log_callback_started(
        self,
        room: nio.MatrixRoom,
        event: nio.RoomMessageFormatted | MatrixMediaEvent,
        *,
        callback_name: str,
    ) -> None:
        """Log Matrix ingress timing without message content."""
        receive_timestamp_ms = int(time.time() * 1000)
        origin_server_ts = origin_server_ts_from_event_source(event.source)
        log_context: dict[str, object] = {
            "callback": callback_name,
            "event_id": event.event_id,
            "room_id": room.room_id,
            "agent_name": self.deps.agent_name,
            "receive_timestamp_ms": receive_timestamp_ms,
        }
        if origin_server_ts is not None:
            log_context["origin_server_ts_ms"] = origin_server_ts
            log_context["matrix_event_receive_lag_ms"] = round(receive_timestamp_ms - float(origin_server_ts), 1)
        self.deps.logger.info("matrix_event_callback_started", **log_context)

    async def _precheck_dispatch_event(
        self,
        room: nio.MatrixRoom,
        event: DispatchEvent | MatrixMediaEvent,
        facts: IngressFacts,
        *,
        is_edit: bool = False,
    ) -> bool:
        """Run the shared prechecks on the event's one classification; return whether the event goes on."""
        async with self.deps.runtime.admission_fence():
            return await self.deps.ingress.precheck_event(room, event, facts, is_edit=is_edit)

    def _mentions_another_participant(
        self,
        room: nio.MatrixRoom,
        source: dict[str, Any],
        facts: IngressFacts,
    ) -> bool | None:
        """Return whom a message mentions: ``None`` nobody, ``False`` this agent, ``True`` only other agents or people."""
        return mentions_another_participant(
            source,
            self.deps.matrix_id,
            self.deps.runtime.config,
            self.deps.runtime_paths,
            room=room,
            requester_user_id=facts.run_requester_id,
            membership_index=self.deps.runtime.agent_reply_memberships,
            trust_skip_mentions=facts.sender_is_managed,
        )

    async def _enqueue_prepared_ingress(
        self,
        room: nio.MatrixRoom,
        event: PreparedIngress,
        *,
        facts: IngressFacts,
        envelope: MessageEnvelope,
        coalescing_thread_id: str | None,
        ticket: IngressTicket,
    ) -> None:
        """Queue one prepared text or media event; the gate decides busy-conversation routing."""
        target = envelope.target
        conversations = self.deps.response_runner.lifecycle_coordinator
        if (
            ticket.claim is not None
            and coalescing_thread_id is None
            and event.raw_event is None
            and ticket.slot.submission_id is None
            and conversations.continued_replies.get(event.event_id) is not None
        ):
            # Dispatch targets a room-lane text singleton without its quote. Media roots can still move with a caption.
            root = self.deps.resolver.build_message_target(
                room_id=room.room_id,
                thread_id=None,
                reply_to_event_id=target.reply_to_event_id,
                event_source=room_level_context_event(event).source,
            )
            if root.resolved_thread_id == event.event_id:
                conversations.hold_interrupted_replay(ticket.claim, room.room_id, event.event_id)
        # A message for someone else, or one the room's reply mode leaves to nobody, must not cut this agent's running
        # response short or show that it waits for this agent.
        mode = facts.mid_turn_mode(event)
        may_be_for_me = not self.deps.turn_policy.not_for_this_agent(
            room,
            event.source,
            target,
            envelope,
            steering=conversations.is_requester_steer(envelope, mode),
        )
        if may_be_for_me:
            ticket.notice = conversations.reserve_waiting_human_message(
                target=target,
                response_envelope=envelope,
                mentions_nobody=self._mentions_another_participant(room, event.source, facts) is None,
                mode=mode,
                visible_event_ids=facts.routed_event_ids or None,
            )
        await self._enqueue_for_dispatch(
            event,
            room,
            facts=facts,
            ticket=ticket,
            coalescing_key=requester_coalescing_key(room.room_id, coalescing_thread_id, facts.lane_requester_id),
        )
        if may_be_for_me:
            mark_waiting_for_approval(self.deps, target, envelope)

    async def _dispatch_prepared_text_like_ingress(
        self,
        *,
        room: nio.MatrixRoom,
        prepared_event: PreparedIngress,
        facts: IngressFacts,
        ticket: IngressTicket,
        coalescing_thread_id: str | None,
    ) -> TurnDispatchOutcome:
        """Run shared ingress dispatch for text events and sidecar text previews."""
        target = self.deps.resolver.build_message_target(
            room_id=room.room_id,
            thread_id=coalescing_thread_id,
            reply_to_event_id=prepared_event.event_id,
            event_source=prepared_event.source,
        )
        content = prepared_event.source.get("content") if isinstance(prepared_event.source, dict) else None
        if facts.source_kind == TRUSTED_INTERNAL_RELAY_SOURCE_KIND and is_voice_echo(facts, content):
            return TurnDispatchOutcome.INTENTIONALLY_IGNORED
        envelope = self.deps.resolver.build_envelope(event=prepared_event, facts=facts, target=target)
        if not hook_ingress_policy(envelope).allow_full_dispatch:
            # A hook relay bypasses coalescing, so its turn would dispatch with exactly these facts: this is where
            # the hook chain's depth limit stops it, before it can run as a command or reach the queue.
            self.deps.logger.debug(
                "Ignoring deep synthetic hook relay before command/response dispatch",
                event_id=prepared_event.event_id,
                source_kind=envelope.source_kind,
                hook_source=envelope.hook_source,
                message_received_depth=envelope.message_received_depth,
            )
            return TurnDispatchOutcome.INTENTIONALLY_IGNORED
        message_text = prepared_event.body.strip()
        if (
            envelope.origin.may_answer_interactive_prompt
            and not facts.aimed_at_owner
            and message_text.isdigit()
            and len(message_text) == 1
        ):
            selection = None
            async with self.deps.runtime.admission_fence():
                # A steward that may only route this sender's digit must leave the prompt and source alone.
                if self.deps.turn_policy.can_reply_to_sender_in_room(facts.run_requester_id, room.room_id):
                    selection = await self.deps.interactive_questions.claim_interactive_text(
                        source_event_id=prepared_event.event_id,
                    )
            if selection is not None:
                # As a reaction's answer does, the response runs on a runner-owned task behind this conversation's
                # earlier messages, so neither its run nor an approval it waits for holds the room's event lane. The
                # queue and that task own the source from here, so a retry of it must not meet this turn's claim.
                ticket.take_claim().release()
                await self.deps.selections.enqueue_interactive_selection(
                    ticket,
                    room,
                    selection=selection,
                    facts=facts,
                    source_event_id=prepared_event.event_id,
                )
                return TurnDispatchOutcome.DEFERRED
        if facts.trusted_user_relay and isinstance(content, dict) and INTERACTIVE_ANSWER_TARGET_KEY in content:
            return TurnDispatchOutcome.INTENTIONALLY_IGNORED
        return await self._dispatch_command_or_enqueue(
            room,
            prepared_event,
            facts=facts,
            envelope=envelope,
            coalescing_thread_id=coalescing_thread_id,
            ticket=ticket,
        )

    async def _dispatch_command_or_enqueue(
        self,
        room: nio.MatrixRoom,
        prepared_event: PreparedIngress,
        *,
        facts: IngressFacts,
        envelope: MessageEnvelope,
        coalescing_thread_id: str | None,
        ticket: IngressTicket,
    ) -> TurnDispatchOutcome:
        """Run one admitted text as the command it is, or queue it."""
        command_text = dispatch_prompt_for_event(prepared_event)
        edited = queued_edit_id(prepared_event.source.get("content")) is not None
        local = None
        if edited:
            local = await self.deps.turn_policy.command_checkpoint_is_local(room.room_id, prepared_event.event_id)
        # A command that started here finishes from its checkpoint, even when a withdrawal left no text to parse.
        resume = local is True
        # Any other replay settles who owns the message before its text counts: a withdrawal can still change that text.
        if local is None:
            facts = await self._with_reply_ownership(prepared_event, facts, command_text, edited=edited)
        is_command = resume or command_for(facts, command_text) is not None
        if (
            not is_command
            and turn_dispatch_recovery_active()
            and command_input(command_text, facts.mention_names).startswith("/")
            and await self.deps.turn_policy.has_command_claim(room.room_id, prepared_event.event_id)
        ):
            facts = replace(facts, recovering_command=True)
            is_command = command_for(facts, command_text) is not None
        if is_command and edited and not resume:
            if local is False:
                return TurnDispatchOutcome.INTENTIONALLY_IGNORED
            # The queue still runs it as a command, and can wait for a withdrawn edit without holding up the room.
            is_command = False
        if is_command:
            return await self._dispatch_command_control_input(
                room=room,
                dispatch_event=prepared_event,
                facts=facts,
                coalescing_thread_id=coalescing_thread_id,
                ticket=ticket,
                resume=resume,
            )
        await self._enqueue_prepared_ingress(
            room,
            prepared_event,
            facts=facts,
            envelope=envelope,
            coalescing_thread_id=coalescing_thread_id,
            ticket=ticket,
        )
        return TurnDispatchOutcome.DEFERRED

    async def _with_reply_ownership(
        self,
        event: PreparedIngress,
        facts: IngressFacts,
        text: str,
        *,
        edited: bool,
    ) -> IngressFacts:
        """Keep a replayed message conversation when it already belongs to one, whatever text it holds now or later.

        The goal its turn recorded, at that exact revision, stays a goal until other text replaces it.
        """
        goal = source_disposition_for(facts, text) if command_for(facts, text) is None else None
        # Only these can have such a turn, so a new ordinary message is not looked up.
        if not (
            edited
            or event.event_id in self.deps.response_runner.lifecycle_coordinator.continued_replies
            or (goal is not None and turn_dispatch_recovery_active())
        ):
            return facts
        recorded = await self.deps.turn_store.get_turn_record(event.event_id)
        if recorded is None:
            return facts
        # A batch made each of its messages conversation, except a goal.
        if not ((goal is None and recorded.is_coalesced) or await self._reply_took_effect(event)):
            return facts
        _, selected_edit_id = (recorded.source_event_revisions or {}).get(event.event_id, (0, None))
        keeps_goal = (
            goal is not None
            and (recorded.source_dispositions or {}).get(event.event_id) is goal
            and queued_edit_id(event.source.get("content")) == selected_edit_id
        )
        return replace(facts, suppress_command=not keeps_goal, suppress_replacement=keeps_goal)

    async def _reply_took_effect(self, event: PreparedIngress) -> bool:
        """Return whether a model reply to this message wrote anything or started a tool, in any of its spans.

        Such a reply keeps its message. A claim alone does not: it precedes the last check of the selected edit.
        """
        replies = self.deps.interactive_questions.replies
        reply = await replies.for_sources((event.event_id,))
        if reply is None or reply.reply_sequence > 0:
            return reply is not None
        spans = await replies.spans(reply.reply_id)
        return bool(await replies.tool_calls(tuple(span.span_id for span in spans)))

    def _mentioned_entity_final_reply(
        self,
        room: nio.MatrixRoom,
        event: nio.RoomMessageFormatted,
    ) -> nio.RoomMessageFormatted | None:
        """Return another entity's completed edit as its reply when that reply mentions this entity."""
        final_reply = self.deps.ingress.entity_final_reply(event)
        if final_reply is None:
            return None
        mentions = analyze_message_mentions(
            final_reply.source,
            self.deps.matrix_id,
            self.deps.runtime.config,
            self.deps.runtime_paths,
            room=room,
            trust_skip_mentions=True,  # entity_final_reply verified the managed sender
        )
        return final_reply if mentions.am_i_mentioned else None

    async def _handle_edit_event(
        self,
        room: nio.MatrixRoom,
        event: nio.RoomMessageFormatted,
        facts: IngressFacts,
    ) -> bool | None:
        """Apply a person's edit to their message still waiting in a queue, or hand it to the edit regenerator.

        An entity's edit changes neither, so a queued message from an entity answers the text it was queued with.
        """
        if facts.sender_is_managed:
            return None
        event_info = EventInfo.from_event(event.source)
        # A steward that only routes this sender still routes their queued message as edited.
        async with self.deps.ingress.admitted_reply_decision(
            facts.lane_requester_id,
            room.room_id,
            unanswered=(event.event_id,),
            or_routed=True,
        ) as allowed:
            if not allowed or await self._edit_queued_message(room, event, event_info, facts):
                return None
        async with self.deps.ingress.admitted_reply_decision(
            facts.lane_requester_id,
            room.room_id,
            unanswered=(event.event_id,),
        ) as allowed:
            if not allowed:
                return None
            return await self.deps.edit_regenerator.handle_message_edit(room, event, event_info, facts)

    async def _edit_queued_message(
        self,
        room: nio.MatrixRoom,
        event: nio.RoomMessageFormatted,
        event_info: EventInfo,
        facts: IngressFacts,
    ) -> bool:
        """Give a message still waiting for its turn the text its sender edited it to; return whether one did."""
        original_event_id, gate = event_info.original_event_id, self.deps.coalescing_gate
        if original_event_id is None or gate.pending_text(room.room_id, original_event_id, event.sender) is None:
            return False
        body, content = await extract_visible_edit_body(
            event.source,
            self._client(),
            config=self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
        )
        if body is None or content is None:
            return False
        # A flush may have taken the message while the edit's text was read.
        queued = gate.pending_text(room.room_id, original_event_id, event.sender)
        if queued is None:
            return False
        _, pending_event = queued
        # The edit settles here, so after a crash only the message replays: the journal keeps it as edited. The queue
        # shows only what the journal stored, and no turn takes the message in between.
        async with pending_event.revising:
            if gate.pending_text(room.room_id, original_event_id, event.sender) is None:
                return False  # A flush took it while an earlier edit was being stored.
            stored = await self.deps.interactive_questions.revise_pending(
                original_event_id,
                edited_source_content(
                    pending_event.event.source["content"],
                    {**content, ROUTE_REVISION_KEY: [event.server_timestamp, event.event_id]},
                ),
            )
            if stored is None:
                return False
            stored_content = stored.source["content"]
            assert isinstance(stored_content, dict)
            if stored_content.get("body"):
                self._show_revision(pending_event, body, stored_content, facts)
            else:
                # An edit already withdrawn is stored without its text, which the queue then replaces before dispatch.
                pending_event.replace_queued_content("", stored_content, for_another_participant=None)
                pending_event.facts = pending_event.facts.for_replacement()
                self.withdraw_queued_edit(room, event.event_id)
        return True

    def withdraw_queued_edit(self, room: nio.MatrixRoom, edit_id: str) -> None:
        """Stop offering a deleted edit to the running reply's judge; the queue finds the surviving text at dispatch."""
        for _, pending_event in self.deps.coalescing_gate.queued_with_edit(room.room_id, edit_id):
            if pending_event.notice is not None:
                pending_event.notice.withdraw_text()

    def _show_revision(
        self,
        pending_event: PendingEvent,
        body: str,
        content: dict[str, Any],
        sender_facts: IngressFacts,
    ) -> None:
        """Show a stored revision in its live view, and renew its notice while it is still queued."""
        room = pending_event.room
        pending_event.replace_queued_content(
            body,
            content,
            for_another_participant=self._mentions_another_participant(room, {"content": content}, sender_facts),
        )
        event = pending_event.event
        # Keep admission-time provenance; only the command's mention facts follow the revision's content.
        facts = self.deps.ingress.classify(event, room_id=room.room_id)
        pending_event.facts = replace(
            pending_event.facts.for_replacement(),
            mention_names=facts.mention_names,
            aimed_at_owner=facts.aimed_at_owner,
        )
        queued = self.deps.coalescing_gate.pending_text(room.room_id, event.event_id, event.sender)
        if queued is not None:
            self._renew_queued_notice(room, *queued)

    async def refresh_queued_revision(self, pending_event: PendingEvent) -> bool | None:
        """Replace a withdrawn edit in one live view, keeping its slot, claim and notice.

        Returns whether the text changed, or None when the message has no answer left here.
        """
        room, event = pending_event.room, pending_event.event
        content = event.source["content"]
        answerable, stored = await self._select_surviving_revision(room.room_id, event.event_id, event.sender, content)
        if stored is not None:
            source, body = await resolve_visible_event_source(
                {**event.source, "content": stored.source["content"]},
                self._client(),
                fallback_body="",
                config=self.deps.runtime.config,
                runtime_paths=self.deps.runtime_paths,
            )
        if pending_event.event is not event:
            return True  # The sender edited it again meanwhile, so the queue asks again about that text.
        if not answerable:
            return None
        if stored is None:
            return False
        # The redaction's callback may not have run yet, and showing the surviving text would clear a Stop.
        withdrawn_edit_id = queued_edit_id(content)
        assert withdrawn_edit_id is not None
        self.withdraw_queued_edit(room, withdrawn_edit_id)
        self._show_revision(pending_event, body, source["content"], pending_event.facts)
        return True

    async def recover_queued_edit(self, event: JournalEvent) -> JournalEvent | None:
        """Return a replayed message with its surviving revision, or None when it has no answer left here."""
        content = event.source["content"]
        assert isinstance(content, dict)
        answerable, stored = await self._select_surviving_revision(event.room_id, event.event_id, event.sender, content)
        if not answerable:
            return None
        # The stored row, not this event with new content: another revision can replay as another event kind.
        return stored or event

    async def _select_surviving_revision(
        self,
        room_id: str,
        event_id: str,
        sender: str,
        content: Mapping[str, object],
    ) -> tuple[bool, JournalEvent | None]:
        """Resolve which revision of a pending message to answer, for its live view and its replay alike.

        Returns whether the message still has an answer here, and its journal row if that now holds another revision.
        It has none once it is gone, no longer actionable, or another agent's command, and keeps ``content`` while
        its edit stands or its command already started here. A read that proves nothing raises.
        """
        stored = None
        while (edit_id := queued_edit_id(content)) is not None:
            redacted = await self.deps.turn_store.redacted_event_ids(room_id, (event_id, edit_id))
            if event_id in redacted:
                return False, None
            if edit_id not in redacted:
                break
            local = await self.deps.turn_policy.command_checkpoint_is_local(room_id, event_id)
            if local is not None:
                return local, stored
            revision = await self.deps.resolver.deps.conversation_reader.hydrator.read_queued_revision(
                room_id,
                event_id,
                previous_edit_id=edit_id,
                is_actionable=partial(
                    queued_revision_is_actionable,
                    sender_is_managed=self.deps.ingress.managed_entity_name_for_sender(sender) is not None,
                ),
            )
            if revision is None:
                return False, None
            if revision.sender != sender or revision.event_id in await self.deps.turn_store.redacted_event_ids(
                room_id,
                (revision.event_id,),
            ):
                msg = "The homeserver has not yet settled the surviving revision of a queued message"
                raise RevisionSnapshotChangedError(msg)
            updated = edited_source_content(content, revision.content)
            updated.pop(ROUTE_REVISION_KEY, None)
            if revision.event_id != event_id or revision.canonicalized_file:
                updated[ROUTE_REVISION_KEY] = [revision.origin_server_ts, revision.event_id]
            stored = await self.deps.interactive_questions.revise_pending(event_id, updated, expected_edit_id=edit_id)
            if stored is None:
                return False, None
            # The row may hold a newer edit, or only the name of one redacted during the write: check what it holds.
            stored_content = stored.source["content"]
            assert isinstance(stored_content, dict)
            content = stored_content
        return True, stored

    def _renew_queued_notice(self, room: nio.MatrixRoom, key: CoalescingKey, pending_event: PendingEvent) -> None:
        """Ask again whether an edited queued message waits for this agent's running response, as ingress asked."""
        conversations = self.deps.response_runner.lifecycle_coordinator
        # The edit is news, but it must not wait on its own previous incarnation.
        if pending_event.claim is not None:
            pending_event.claim.finish_replay_preparation()
        conversations.note_edited_source(pending_event.event.event_id)
        if pending_event.selection is not None:
            # An answer to an interactive question never waits as a follow-up, and its dispatch releases no notice.
            return
        event = pending_event.event
        target = self.deps.resolver.build_message_target(
            room_id=room.room_id,
            thread_id=key.thread_id,
            reply_to_event_id=event.event_id,
            event_source=event.source,
        )
        envelope = self.deps.resolver.build_envelope(event=event, facts=pending_event.facts, target=target)
        mode = pending_event.facts.mid_turn_mode(event)
        if self.deps.turn_policy.not_for_this_agent(
            room,
            event.source,
            target,
            envelope,
            steering=conversations.is_requester_steer(envelope, mode),
        ):
            if (notice := pending_event.notice) is not None:
                if notice.active and not notice.stopped_reply:
                    notice.release()
                    pending_event.notice = None
                else:
                    # Keep a held handle, or one that stopped a reply, so a later revision cannot signal another.
                    notice.disarm()
                    notice.hide_for_other_agent()
            return
        mentions_nobody = event.for_another_participant is None
        if pending_event.notice is None:
            pending_event.notice = conversations.reserve_waiting_human_message(
                target=target,
                response_envelope=envelope,
                mentions_nobody=mentions_nobody,
                # The gate kept the mode the message was sent with on its edited content.
                mode=mode,
                visible_event_ids=pending_event.facts.routed_event_ids or None,
            )
        else:
            pending_event.notice.update(envelope, mentions_nobody=mentions_nobody)
        # The reaction's transaction ID is stable, so a message that already shows ⏳ gets no second one.
        mark_waiting_for_approval(self.deps, target, envelope)

    def _log_unplaceable_event(self, room: nio.MatrixRoom, event: DispatchEvent | MatrixMediaEvent) -> None:
        """Record an event left unanswered because its relation target cannot be read.

        Without that target there is no conversation to place the event in,
        and asking the homeserver again gets the same refusal, so retrying the
        turn would only hold up every later event in the room.
        """
        self.deps.logger.warning(
            "relation_target_unavailable",
            event_id=event.event_id,
            room_id=room.room_id,
            sender=event.sender,
        )

    async def _notify_command_target_not_ready(
        self,
        room: nio.MatrixRoom,
        event: nio.RoomMessageFormatted,
        *,
        facts: IngressFacts,
    ) -> bool:
        """Fail one command visibly when its conversation cannot be resolved yet.

        The bot the command is aimed at says so; its thread is unread, so the thread's agent is not known.
        """
        command = command_for(facts, dispatch_prompt_for_event(event))
        if command is None:
            return False
        requester_user_id = facts.run_requester_id
        self.deps.logger.warning(
            "command_target_not_ready",
            event_id=event.event_id,
            room_id=room.room_id,
            sender=event.sender,
        )
        async with self.deps.ingress.admitted_reply_decision(
            requester_user_id,
            room.room_id,
            unanswered=(event.event_id,),
        ) as allowed:
            if not allowed:
                return True
            analysis = analyze_message_mentions(
                event.source,
                self.deps.matrix_id,
                self.deps.runtime.config,
                self.deps.runtime_paths,
                room=room,
                trust_skip_mentions=facts.sender_is_managed,
            )
            # A notice queued here could be retried outside the contact-room guard.
            if send_refused(room.room_id) or (
                facts.origin.blocks_unmentioned_managed_sender and not analysis.am_i_mentioned
            ):
                await self.deps.visible_responses.settle_source_events_ignored(TurnRecord.create([event.event_id]))
                return True
            # A model selection names one device: no other bot answers for it, and that bot shares the command's claim.
            content = event.source.get("content", {}) if command.type is CommandType.MODEL else {}
            client = self._client()
            addressed_elsewhere = model_selection_targets_other_runtime(content, client.user_id, client.device_id)
            if not addressed_elsewhere and await self.deps.turn_policy.aims_command_at_me(
                room,
                requester_user_id,
                command,
                analysis.raw_mentioned_agents,
                source_event_id=event.event_id,
                names_me=model_selection_names_runtime(content, client.user_id),
            ):
                target = self.deps.resolver.build_message_target(
                    room_id=room.room_id,
                    thread_id=None,
                    reply_to_event_id=event.event_id,
                    event_source=event.source,
                )
                pending_turn, response_event_id = await self.deps.visible_responses.prepare_visible_delivery_turn(
                    TurnRecord.create([event.event_id]),
                    requester_id=requester_user_id,
                    target=target,
                )
                if pending_turn is None:
                    return True
                response_event_id = await self.deps.visible_responses.deliver_recoverable_text(
                    pending_turn,
                    target=target,
                    response_text=(
                        "I could not run that command yet: the conversation it targets "
                        "is still being resolved. Please resend it in a moment."
                    ),
                    # One notice, then the turn is terminal, so this send satisfies
                    # the outbox's once-per-(turn, stage) rule.
                    recovered_response_event_id=response_event_id,
                )
                await self.deps.turn_store.record_responded_turn(
                    canonicalize_turn_record(pending_turn, response_event_id=response_event_id),
                )
                return True
            await self.deps.visible_responses.settle_source_events_ignored(TurnRecord.create([event.event_id]))
            return True

    async def _dispatch_command_control_input(
        self,
        *,
        room: nio.MatrixRoom,
        dispatch_event: PreparedIngress,
        facts: IngressFacts,
        coalescing_thread_id: str | None,
        ticket: IngressTicket,
        resume: bool = False,
    ) -> TurnDispatchOutcome:
        """Dispatch or resume one command as a control input without entering the gate, under its ingress claim."""
        # A command an entity wrote for a human runs with that human's authority, as its conversation would;
        # handle_command refuses the commands only the human may send.
        pending_event = PendingEvent(
            event=dispatch_event,
            room=room,
            facts=facts,
        )
        key = requester_coalescing_key(room.room_id, coalescing_thread_id, facts.lane_requester_id)
        turn = build_prepared_turn(
            key,
            [pending_event],
            queues_other_run=partial(self.deps.coalescing_gate.queues_other_run, key),
        )
        dispatch = self.deps.dispatcher.resume_command if resume else self.deps.dispatcher.dispatch_turn
        if await dispatch(replace(turn, claims=(ticket.take_claim(),))):
            return TurnDispatchOutcome.INTENTIONALLY_IGNORED
        # Its claim was refused as a fresh claim of this turn would be now, so the callback ends as that refusal does:
        # a retry would only reach the same refusal.
        if await ticket.refusal_defers(turn.handled_turn):
            return TurnDispatchOutcome.DEFERRED
        return TurnDispatchOutcome.INTENTIONALLY_IGNORED

    async def _adaptive_text_debounce_seconds(
        self,
        event: PreparedIngress,
        room: nio.MatrixRoom,
        *,
        facts: IngressFacts,
        key: CoalescingKey,
    ) -> float:
        """Resolve adaptive eligibility before queue admission without delaying ordinary text."""
        if submission_marker_from_source(event.source) is not None:
            return 0.0  # Marked events use the composer's submission window instead.
        participation = agent_participation(self.deps.runtime.config, self.deps.agent_name)
        if (
            participation is None
            or participation.debounce_seconds <= 0
            or key.thread_id is None
            or facts.source_kind != MESSAGE_SOURCE_KIND
            or not facts.origin.may_answer_interactive_prompt
        ):
            return 0.0
        mention_context = await self.deps.resolver.extract_mention_context(room, event, thread_id=key.thread_id)
        if (
            self.deps.turn_policy.may_use_adaptive_participation_before_history(
                context=mention_context,
                room=room,
                requester_user_id=facts.lane_requester_id,
            )
            is None
        ):
            return 0.0
        context = await self.deps.resolver.extract_dispatch_context(
            room,
            event,
            thread_id=key.thread_id,
            requester_id=facts.run_requester_id,
        )
        selected = self.deps.turn_policy.adaptive_participation(
            context=context,
            room=room,
            requester_user_id=facts.lane_requester_id,
        )
        return selected.debounce_seconds if selected is not None else 0.0

    async def _enqueue_for_dispatch(
        self,
        event: PreparedIngress,
        room: nio.MatrixRoom,
        *,
        facts: IngressFacts,
        ticket: IngressTicket,
        coalescing_key: CoalescingKey,
    ) -> None:
        """Route one prepared inbound event through the live coalescing gate."""
        dispatch_timing = get_dispatch_pipeline_timing(event.source)
        if dispatch_timing is not None:
            dispatch_timing.mark("gate_enter")
        enqueue_start = time.monotonic()
        text_debounce_seconds = await self._adaptive_text_debounce_seconds(
            event,
            room,
            facts=facts,
            key=coalescing_key,
        )
        # Coalescing keys and lanes stay on the sender; the batch runs, and splits, by the effective requester.
        pending_event = PendingEvent(
            text_debounce_seconds=text_debounce_seconds,
            event=replace(
                event,
                turn_dispatch_recovery=turn_dispatch_recovery_active(),
                for_another_participant=self._mentions_another_participant(room, event.source, facts),
            ),
            room=room,
            facts=facts,
        )
        ticket.admit(coalescing_key, pending_event)
        emit_elapsed_timing(
            "ingress_handoff.enqueue_for_dispatch",
            enqueue_start,
            source_kind=facts.source_kind,
            timing_scope=event_timing_scope(event.event_id),
        )

    async def handle_text_event(self, room: nio.MatrixRoom, event: nio.RoomMessageFormatted) -> TurnDispatchOutcome:
        """Handle one inbound text event from its journal callback.

        A personal-room onboarding command goes first, then a reply to an
        approval card, then the event as a turn. Its provenance is classified
        once, for all three.
        """
        receipt_time = time.monotonic()
        event_info = EventInfo.from_event(event.source)
        # Another entity's finished reply arrives as an edit of its placeholder; its mentions dispatch like a message.
        final_reply = self._mentioned_entity_final_reply(room, event) if event_info.is_edit else None
        is_edit = event_info.is_edit and final_reply is None
        turn_event = event if final_reply is None else final_reply
        facts = self.deps.ingress.classify(
            turn_event,
            source_kind=EDIT_SOURCE_KIND if is_edit else None,
            room_id=room.room_id,
        )
        if await self.deps.personal_room_command(room, event, facts.lane_requester_id):
            return TurnDispatchOutcome.INTENTIONALLY_IGNORED
        if facts.routed_event_ids:
            team_owner = event.source.get(ROUTE_TEAM_OWNER_KEY)
            addressed = (
                team_owner == self.deps.matrix_id.full_id
                if team_owner is not None
                else self.deps.resolver.pre_hydration_mentions(room=room, event=event)[1]
            )
            # Every bot ran its hooks for the person's message; only the named owner handles the hidden route.
            if not addressed:
                return TurnDispatchOutcome.INTENTIONALLY_IGNORED
        self._log_callback_started(room, event, callback_name="message")
        ticket = None
        approval_card_event_id = event_info.reply_to_event_id
        if approval_card_event_id is not None and is_process_active_approval_card(approval_card_event_id):
            # The approval lookup awaits, so a reply that falls through to a turn takes its place in the lane first:
            # a later message cannot overtake it.
            ticket = self.reserve_prompt_ingress_order(
                room,
                facts.lane_requester_id,
                receipt_time=receipt_time,
                submission_id=None if is_edit else _submission_id_from_source(turn_event.source),
            )
        try:
            if await self._approval_reply_consumed(room, event):
                # Its card answers it, so a message that waited for the approval is not skipped as older than it.
                await self.deps.turn_store.record_turn(TurnRecord.create([event.event_id]), room_id=room.room_id)
                return TurnDispatchOutcome.INTENTIONALLY_IGNORED
            async with self.deps.resolver.turn_lookup_scope():
                return await self._handle_message_inner(
                    room,
                    event,
                    turn_event,
                    facts,
                    is_edit=is_edit,
                    receipt_time=receipt_time,
                    ticket=ticket,
                )
        finally:
            if ticket is not None:
                ticket.close()

    async def _approval_reply_consumed(self, room: nio.MatrixRoom, event: nio.RoomMessageFormatted) -> bool:
        """Route a reply to an approval card only to the approval consumer, claimed durably before any effect."""
        approval_claimed = self.deps.semantic_consumer() is SemanticConsumer.APPROVAL_REPLY

        async def claim_approval_reply() -> None:
            nonlocal approval_claimed
            await self.deps.claim_semantic_consumer(SemanticConsumer.APPROVAL_REPLY)
            approval_claimed = True

        approval_handled = await maybe_handle_tool_approval_reply(
            room=room,
            event=event,
            config=self.deps.runtime.config,
            runtime_paths=self.deps.runtime_paths,
            orchestrator=self.deps.runtime.orchestrator,
            logger=self.deps.logger,
            before_consume=None if approval_claimed else claim_approval_reply,
            membership_index=self.deps.runtime.agent_reply_memberships,
        )
        return approval_claimed or approval_handled

    async def _handle_message_inner(
        self,
        room: nio.MatrixRoom,
        event: nio.RoomMessageFormatted,
        turn_event: nio.RoomMessageFormatted,
        facts: IngressFacts,
        *,
        is_edit: bool,
        receipt_time: float,
        ticket: IngressTicket | None,
    ) -> TurnDispatchOutcome:
        """Handle one text message as a turn inside the per-turn conversation lookup scope.

        ``turn_event`` is the event the turn reads, a finished reply in place of
        the edit that delivered it, and ``facts`` its provenance.
        """
        event_content = event.source.get("content") if isinstance(event.source, dict) else None
        is_nonterminal_stream = isinstance(event_content, dict) and is_unfinished_reply(event_content)
        # A placeholder still streaming names no requester, so refusing it here would mark the turn its finished
        # reply needs as handled.
        if not isinstance(event.body, str) or is_nonterminal_stream:
            return TurnDispatchOutcome.INTENTIONALLY_IGNORED
        event = turn_event
        if not await self._precheck_dispatch_event(room, event, facts, is_edit=is_edit):
            return TurnDispatchOutcome.INTENTIONALLY_IGNORED
        await ensure_room_membership_synced(self._client(), room, sender_id=facts.lane_requester_id)

        dispatch_timing = create_dispatch_pipeline_timing(
            event_id=event.event_id,
            room_id=room.room_id,
        )
        attach_dispatch_pipeline_timing(event.source, dispatch_timing)
        if ticket is None:
            ticket = self.reserve_prompt_ingress_order(
                room,
                facts.lane_requester_id,
                receipt_time=receipt_time,
                submission_id=None if is_edit else _submission_id_from_source(turn_event.source),
            )
        try:
            if is_edit:
                ticket.close()
                handed_off = await self._handle_edit_event(room, event, facts)
                return TurnDispatchOutcome.DEFERRED if handed_off is True else TurnDispatchOutcome.INTENTIONALLY_IGNORED
            claimed = await ticket.claim_turn(
                TurnRecord.create([event.event_id], discovery_event_ids=facts.discovery_event_ids, completed=False),
            )
            if claimed is not None:
                return claimed
            return await self._ingest_live_text_event(
                room,
                event,
                facts,
                ticket=ticket,
            )
        finally:
            ticket.close()

    async def _ingest_live_text_event(
        self,
        room: nio.MatrixRoom,
        event: nio.RoomMessageFormatted,
        facts: IngressFacts,
        *,
        ticket: IngressTicket,
    ) -> TurnDispatchOutcome:
        """Resolve, normalize, and admit one live (non-edit) text event."""
        try:
            ingress_thread_id = await self.deps.resolver.coalescing_thread_id(room, event)
        except ThreadMembershipLookupError as exc:
            if await self._notify_command_target_not_ready(room, event, facts=facts):
                return TurnDispatchOutcome.INTENTIONALLY_IGNORED
            if isinstance(exc, RelatedEventUnavailableError):
                self._log_unplaceable_event(room, event)
                return TurnDispatchOutcome.INTENTIONALLY_IGNORED
            raise
        self.deps.logger.info(
            "Received message",
            event_id=event.event_id,
            room_id=room.room_id,
            sender=event.sender,
            thread_id=ingress_thread_id,
        )
        return await self._normalize_and_dispatch_text(
            room,
            event,
            facts,
            ticket=ticket,
            coalescing_thread_id=ingress_thread_id,
        )

    async def handle_media_event(self, room: nio.MatrixRoom, event: MatrixMediaEvent) -> TurnDispatchOutcome:
        """Handle one inbound media event from its journal callback."""
        receipt_time = time.monotonic()
        self._log_callback_started(room, event, callback_name="media")
        async with self.deps.resolver.turn_lookup_scope():
            return await self._handle_media_message_inner(room, event, receipt_time=receipt_time)

    async def _handle_media_message_inner(
        self,
        room: nio.MatrixRoom,
        event: MatrixMediaEvent,
        *,
        receipt_time: float,
    ) -> TurnDispatchOutcome:
        """Handle one media event inside the per-turn conversation lookup scope."""
        facts = self.deps.ingress.classify(event, source_kind=_media_source_kind(event), room_id=room.room_id)
        if not await self._precheck_dispatch_event(room, event, facts):
            return TurnDispatchOutcome.INTENTIONALLY_IGNORED
        dispatch_timing = create_dispatch_pipeline_timing(
            event_id=event.event_id,
            room_id=room.room_id,
        )
        attach_dispatch_pipeline_timing(event.source, dispatch_timing)
        if is_audio_message_event(event) and facts.sender_is_managed:
            self.deps.logger.debug(
                "Ignoring agent audio event for voice transcription",
                event_id=event.event_id,
                sender=event.sender,
            )
            return TurnDispatchOutcome.INTENTIONALLY_IGNORED
        await ensure_room_membership_synced(self._client(), room, sender_id=facts.lane_requester_id)
        ticket = self.reserve_prompt_ingress_order(
            room,
            facts.lane_requester_id,
            receipt_time=receipt_time,
            submission_id=_submission_id_from_source(event.source),
        )
        try:
            claimed = await ticket.claim_turn(TurnRecord.create([event.event_id], completed=False))
            if claimed is not None:
                return claimed
            if is_audio_message_event(event):
                try:
                    dispatch_outcome = await self.deps.voice.admit(
                        room,
                        event,
                        facts,
                        dispatch_timing=dispatch_timing,
                        ticket=ticket,
                    )
                except RelatedEventUnavailableError:
                    self._log_unplaceable_event(room, event)
                    return TurnDispatchOutcome.INTENTIONALLY_IGNORED
            else:
                try:
                    coalescing_thread_id = await self.deps.resolver.coalescing_thread_id(room, event)
                except RelatedEventUnavailableError:
                    self._log_unplaceable_event(room, event)
                    return TurnDispatchOutcome.INTENTIONALLY_IGNORED
                if is_file_message_event(event) and is_v2_sidecar_text_preview(event.source):
                    dispatch_outcome = await self._normalize_and_dispatch_text(
                        room,
                        event,
                        facts,
                        ticket=ticket,
                        coalescing_thread_id=coalescing_thread_id,
                    )
                elif is_matrix_media_dispatch_event(event):
                    target = self.deps.resolver.build_message_target(
                        room_id=room.room_id,
                        thread_id=coalescing_thread_id,
                        reply_to_event_id=event.event_id,
                        event_source=event.source,
                    )
                    await self._enqueue_prepared_ingress(
                        room,
                        prepare_media_ingress(event),
                        facts=facts,
                        envelope=self.deps.resolver.build_envelope(event=event, facts=facts, target=target),
                        coalescing_thread_id=coalescing_thread_id,
                        ticket=ticket,
                    )
                    dispatch_outcome = TurnDispatchOutcome.DEFERRED
                else:
                    dispatch_outcome = TurnDispatchOutcome.INTENTIONALLY_IGNORED
        finally:
            ticket.close()
        return dispatch_outcome

    async def _normalize_and_dispatch_text(
        self,
        room: nio.MatrixRoom,
        event: nio.RoomMessageFormatted | FileMessageEvent,
        facts: IngressFacts,
        *,
        ticket: IngressTicket,
        coalescing_thread_id: str | None,
    ) -> TurnDispatchOutcome:
        """Normalize a text message or sidecar preview, then dispatch it."""
        dispatch_timing = get_dispatch_pipeline_timing(event.source)
        if dispatch_timing is not None:
            dispatch_timing.mark("ingress_normalize_start")
        prepared_event = await self.deps.normalizer.resolve_text_event(TextNormalizationRequest(event=event))
        if dispatch_timing is not None:
            dispatch_timing.mark("ingress_normalize_ready")
        attach_dispatch_pipeline_timing(prepared_event.source, dispatch_timing)
        return await self._dispatch_prepared_text_like_ingress(
            room=room,
            prepared_event=prepared_event,
            facts=facts,
            ticket=ticket,
            coalescing_thread_id=coalescing_thread_id,
        )
