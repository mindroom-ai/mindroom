"""Admit an answer to an interactive question behind earlier ingress, then run its response."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from mindroom import interactive
from mindroom.ai_run_metadata import build_terminal_note_ai_run_metadata_content
from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.coalescing.batch import PendingEvent, requester_coalescing_key
from mindroom.delivery_gateway import SendTextRequest
from mindroom.dispatch_handoff import PreparedIngress
from mindroom.dispatch_source import INTERACTIVE_SELECTION_SOURCE_KIND, MESSAGE_SOURCE_KIND
from mindroom.error_handling import log_reply_error
from mindroom.hooks.context import MessageEnvelope
from mindroom.matrix.guarded_rooms import send_refused
from mindroom.matrix.member_display_names import room_member_display_names
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT
from mindroom.matrix_content_keys import STREAM_STATUS_ERROR, STREAM_STATUS_KEY
from mindroom.reply_presentation import PROGRESS_PLACEHOLDER
from mindroom.reply_turn.request import ResponseRequest
from mindroom.response_lifecycle import response_lifecycle_reservation_context
from mindroom.response_sources import Owned, ResponseSources
from mindroom.turn_policy import ResponseAction
from mindroom.turn_record import TurnRecord, canonicalize_turn_record
from mindroom.turns.facts import IngressFacts

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine

    import nio
    import structlog

    from mindroom.active_runs import ActiveRunPublisher
    from mindroom.coalescing.batch import PreparedTurn
    from mindroom.coalescing.ingress_ticket import IngressTicket
    from mindroom.constants import RuntimePaths
    from mindroom.conversation_resolver import ConversationResolver
    from mindroom.delivery_gateway import DeliveryGateway
    from mindroom.event_journal.models import JournalEvent
    from mindroom.ingress_validation import IngressValidator
    from mindroom.interactive_models import InteractiveSelection
    from mindroom.message_target import MessageTarget
    from mindroom.response_runner import ResponseRunner
    from mindroom.turn_store import TurnStore
    from mindroom.visible_response_reconciliation import VisibleResponseReconciler

__all__ = ["InteractiveSelectionDispatch", "InteractiveSelections", "InteractiveSelectionsDeps"]

# A selection queues as an ``interactive_selection`` barrier behind earlier ingress, but its
# answer replies to a message, so mid-turn judging treats it as one.
_SELECTION_RESPONSE_SOURCE_KIND = MESSAGE_SOURCE_KIND


@dataclass(frozen=True)
class InteractiveSelectionDispatch:
    """One admitted selection carried through receipt-ordered coalescing, which dispatch then runs.

    Its barrier event is the answering event, whose turn carries that event's facts with the selection source kind.
    """

    selection: InteractiveSelection
    response_target: MessageTarget
    visible_event_ids: tuple[str, ...] | None = None
    interactive_prompt_source_event_id: str | None = None


def _allow_active_run(_room_id: str) -> bool:
    return True


@dataclass(frozen=True)
class InteractiveSelectionsDeps:
    """Collaborators needed to admit and run interactive selections."""

    logger: structlog.stdlib.BoundLogger
    runtime_paths: RuntimePaths
    agent_name: str
    resolver: ConversationResolver
    ingress: IngressValidator
    response_runner: ResponseRunner
    delivery_gateway: DeliveryGateway
    turn_store: TurnStore
    visible_responses: VisibleResponseReconciler
    retry_dispatch_sources: Callable[[str, tuple[str, ...]], None]
    settle_dispatch_sources: Callable[[tuple[str, ...]], Awaitable[None]]
    read_selection: Callable[[str], Awaitable[InteractiveSelection | None]]
    dispatch_source_is_terminal: Callable[[str], Coroutine[Any, Any, bool]]
    active_runs: ActiveRunPublisher | None = None
    can_publish_active_run: Callable[[str], bool] = _allow_active_run


@dataclass
class InteractiveSelections:
    """Own one interactive selection from its answer's admission to its recorded response."""

    deps: InteractiveSelectionsDeps

    def _interactive_selection_response_envelope(
        self,
        *,
        target: MessageTarget,
        facts: IngressFacts,
        source_event_id: str,
        selected_value: str,
    ) -> MessageEnvelope:
        """Build the canonical response envelope for one interactive selection."""
        return MessageEnvelope(
            source_event_id=source_event_id,
            target=target,
            body=f"The user selected: {selected_value}",
            attachment_ids=(),
            mentioned_agents=(),
            agent_name=self.deps.agent_name,
            origin=replace(facts, source_kind=_SELECTION_RESPONSE_SOURCE_KIND).origin,
        )

    def _selection_turn_record(
        self,
        selection: InteractiveSelection,
        *,
        facts: IngressFacts,
        source_event_id: str,
        response_target: MessageTarget,
    ) -> TurnRecord:
        """Build the canonical turn record for one interactive selection."""
        return self.deps.turn_store.attach_response_context(
            TurnRecord.create(
                [source_event_id],
                discovery_event_ids=(
                    (selection.question_event_id,) if source_event_id != selection.question_event_id else ()
                ),
                requester_id=facts.run_requester_id,
            ),
            history_scope=self.deps.turn_store.response_history_scope(ResponseAction(kind="individual")),
            conversation_target=response_target,
        )

    async def enqueue_plugin_answer(
        self,
        room: nio.MatrixRoom,
        event: JournalEvent,
        reserve_ingress: Callable[[nio.MatrixRoom, str], IngressTicket],
    ) -> None:
        """Place one journaled choice behind earlier work in the requester's lane."""
        source = event.source
        selection = await self.deps.read_selection(event.event_id)
        if selection is None:
            await self.deps.settle_dispatch_sources((event.event_id,))
            return
        requester = cast("str", source["run_requester_id"])
        contact_owner = cast("str | None", source["contact_owner_id"])
        facts = IngressFacts(
            physical_sender=event.sender,
            physical_sender_is_human=True,
            source_kind=MESSAGE_SOURCE_KIND,
            lane_requester_id=requester,
            acting_requester_id=contact_owner,
            contact_owner_substituted=contact_owner is not None,
        )
        ticket = reserve_ingress(room, requester)
        try:
            await self.enqueue_interactive_selection(
                ticket,
                room,
                selection=selection,
                facts=facts,
                source_event_id=event.event_id,
                visible_event_ids=(),
                interactive_prompt_source_event_id=cast("str", source["prompt_source_event_id"]),
            )
        finally:
            ticket.close()

    async def _start_interactive_selection(
        self,
        room: nio.MatrixRoom,
        dispatch: InteractiveSelectionDispatch,
        *,
        facts: IngressFacts,
        source_event_id: str,
    ) -> None:
        """Transfer one selection response from journal dispatch to runner ownership."""
        response_target = dispatch.response_target
        selection_turn = self._selection_turn_record(
            dispatch.selection,
            facts=facts,
            source_event_id=source_event_id,
            response_target=response_target,
        )
        response_envelope = self._interactive_selection_response_envelope(
            target=response_target,
            facts=facts,
            source_event_id=source_event_id,
            selected_value=dispatch.selection.selected_value,
        )
        try:
            reservation = await self.deps.response_runner.lifecycle_coordinator.reserve_response_lifecycle(
                response_envelope,
                visible_event_ids=dispatch.visible_event_ids,
            )
        except BaseException:
            self.deps.retry_dispatch_sources(response_target.room_id, (source_event_id,))
            raise

        async def run_owned_response() -> None:
            response_claim_transferred = False
            try:
                on_lock_wait = (
                    partial(self.deps.active_runs.track, room.room_id, response_target.resolved_thread_id)
                    if self.deps.active_runs is not None and self.deps.can_publish_active_run(room.room_id)
                    else None
                )
                with response_lifecycle_reservation_context(reservation):
                    await reservation.wait_until_acquired(on_lock_wait=on_lock_wait)
                    response_claim_transferred = True
                    source_handed_off = await self._handle_interactive_selection(
                        room,
                        selection=dispatch.selection,
                        facts=facts,
                        source_event_id=source_event_id,
                        response_target=response_target,
                        visible_event_ids=dispatch.visible_event_ids,
                        interactive_prompt_source_event_id=dispatch.interactive_prompt_source_event_id,
                    )
                # A reply's terminal delivery settles the selection in its outbox
                # transaction; a selection no reply took, such as an
                # already-terminal replay with nothing to deliver, settles here.
                if not source_handed_off:
                    await self.deps.settle_dispatch_sources((source_event_id,))
            except BaseException:
                if not response_claim_transferred:
                    self.deps.retry_dispatch_sources(response_target.room_id, (source_event_id,))
                raise
            finally:
                await reservation.release()

        owned_response = run_owned_response()
        try:
            self.deps.response_runner.inbox.track_inbox_response(
                owned_response,
                name=f"interactive_selection_response:{source_event_id}",
                room_id=response_target.room_id,
                recovery_proof_ready=lambda: self.deps.turn_store.response_recovery_ready(selection_turn),
                source_event_ids=(source_event_id,),
            )
        except BaseException:
            owned_response.close()
            await reservation.release()
            self.deps.retry_dispatch_sources(response_target.room_id, (source_event_id,))
            raise
        # Ownership registration is synchronous, and the task cannot execute
        # until this callback yields after reporting its deferred handoff.

    def _interactive_selection_target(
        self,
        room_id: str,
        selection: InteractiveSelection,
    ) -> MessageTarget:
        """Return the canonical response target for one interactive selection."""
        return self.deps.resolver.build_message_target(
            room_id=room_id,
            thread_id=selection.thread_id,
            reply_to_event_id=selection.question_event_id,
        )

    async def enqueue_interactive_selection(
        self,
        ticket: IngressTicket,
        room: nio.MatrixRoom,
        *,
        selection: InteractiveSelection,
        facts: IngressFacts,
        source_event_id: str,
        visible_event_ids: tuple[str, ...] | None = None,
        interactive_prompt_source_event_id: str | None = None,
    ) -> None:
        """Queue a selection handoff as a FIFO barrier behind earlier ingress.

        ``facts`` classify the answering event: a digit message or a reaction.
        """
        response_target = self._interactive_selection_target(room.room_id, selection)
        facts = replace(facts, source_kind=INTERACTIVE_SELECTION_SOURCE_KIND)
        pending_event = PendingEvent(
            event=PreparedIngress(
                sender=facts.physical_sender,
                event_id=source_event_id,
                body="",
                source={},
            ),
            room=room,
            facts=facts,
            selection=InteractiveSelectionDispatch(
                selection=selection,
                response_target=response_target,
                visible_event_ids=visible_event_ids,
                interactive_prompt_source_event_id=interactive_prompt_source_event_id,
            ),
        )
        ticket.admit(
            requester_coalescing_key(
                room.room_id,
                response_target.lifecycle_key.thread_id,
                facts.run_requester_id,
            ),
            pending_event,
        )

    async def dispatch_selection_turn(self, turn: PreparedTurn) -> bool:
        """Start one receipt-ordered selection barrier and transfer its source to the runner; False for any other turn."""
        dispatch = turn.selection
        if dispatch is None:
            return False
        if len(turn.handled_turn.source_event_ids) != 1:
            msg = "Interactive selection dispatch must be a single FIFO barrier"
            raise ValueError(msg)
        await self._start_interactive_selection(
            turn.room,
            dispatch,
            facts=turn.facts,
            source_event_id=turn.event.event_id,
        )
        return True

    async def _handle_interactive_selection(
        self,
        room: nio.MatrixRoom,
        *,
        selection: InteractiveSelection,
        facts: IngressFacts,
        source_event_id: str,
        response_target: MessageTarget,
        visible_event_ids: tuple[str, ...] | None = None,
        interactive_prompt_source_event_id: str | None = None,
    ) -> bool:
        """Authorize and execute one selection after its caller transfers claim ownership, and own its settlement."""
        try:
            async with self.deps.ingress.admitted_reply_decision(
                facts.run_requester_id,
                room.room_id,
                unanswered=(source_event_id,),
            ) as allowed:
                if not allowed:
                    return False
                return await self._execute_admitted_interactive_selection(
                    room,
                    selection=selection,
                    facts=facts,
                    source_event_id=source_event_id,
                    response_target=response_target,
                    visible_event_ids=visible_event_ids,
                    interactive_prompt_source_event_id=interactive_prompt_source_event_id,
                )
        except BaseException as error:
            if await run_coroutine_until_complete(self.deps.dispatch_source_is_terminal(source_event_id)):
                if isinstance(error, asyncio.CancelledError):
                    raise
                return False
            raise

    async def _execute_admitted_interactive_selection(
        self,
        room: nio.MatrixRoom,
        *,
        selection: InteractiveSelection,
        facts: IngressFacts,
        source_event_id: str,
        response_target: MessageTarget,
        visible_event_ids: tuple[str, ...] | None = None,
        interactive_prompt_source_event_id: str | None = None,
    ) -> bool:
        """Execute one authorized selection while replacement admission remains reserved."""
        plugin_answer = interactive_prompt_source_event_id is not None
        if await self._interactive_selection_is_durably_terminal(room.room_id, source_event_id) or (
            plugin_answer and await self._settle_missing_plugin_selection(source_event_id)
        ):
            return False
        selection_handled_turn = self._selection_turn_record(
            selection,
            facts=facts,
            source_event_id=source_event_id,
            response_target=response_target,
        )
        pending_turn = await self.deps.turn_store.record_pending_turn(selection_handled_turn)
        # Redaction can discard an edited revision while leaving the logical question visible.
        # Check before retrying a missing turn, and even if the turn record succeeded.
        if plugin_answer and await self._settle_missing_plugin_selection(source_event_id):
            return False
        if pending_turn is None or pending_turn.deleted_sources:
            await self._require_durable_interactive_selection(room.room_id, source_event_id)
            return False
        selection_handled_turn = pending_turn.record
        lease_cm = (
            self.deps.active_runs.track(room.room_id, response_target.resolved_thread_id)
            if self.deps.active_runs is not None and self.deps.can_publish_active_run(room.room_id)
            else nullcontext()
        )
        async with lease_cm:
            # Contact turns run under the room's send guard; they have no visible Thinking placeholder.
            ack_event_id = interactive_span_id = None
            if not send_refused(room.room_id):
                # This acknowledgement is the placeholder the selection's answer then
                # edits, which is what its `interactive_span_id` below says, so it
                # is the turn's initial delivery and not its answer. Staging it that way
                # also keeps it from settling the journal source: a placeholder
                # discharges nothing, and a crash before the model finished would
                # otherwise leave "Thinking..." in the room with
                # nothing pending to replay.
                ack_event_id, interactive_span_id = await self.deps.visible_responses.deliver_selection_acknowledgement(
                    selection_handled_turn,
                    target=response_target,
                    # The answered question card already shows the choice, so this is the
                    # Thinking placeholder every reply starts with.
                    response_text=PROGRESS_PLACEHOLDER,
                    delivery_turn_id=source_event_id,
                    # The answer sends no placeholder of its own, so this one names the model as that placeholder would.
                    ai_run_content=self.deps.response_runner.placeholder_ai_run_content(
                        response_target,
                        requester_id=facts.run_requester_id,
                    ),
                    turn_restrictions=facts.restrictions,
                )
                if not ack_event_id:
                    self.deps.logger.error(
                        "Failed to send acknowledgment for interactive selection",
                        source_event_id=source_event_id,
                    )
                    raise self._interactive_selection_retry_error(source_event_id)
            pending_event_ids = tuple(dict.fromkeys((source_event_id, *selection_handled_turn.source_event_ids)))
            try:
                # The selection has no inbound attachments. Its reply builds those from the final thread history.
                request = ResponseRequest(
                    prompt=interactive.build_selection_prompt(selection),
                    thread_history=(),
                    requires_model_history_refresh=selection.thread_id is not None,
                    selection_thread_id=selection.thread_id,
                    sources=ResponseSources(
                        pending_event_ids=pending_event_ids,
                        logical_source_event_ids=selection_handled_turn.source_event_ids,
                        discovery_event_ids=selection_handled_turn.discovery_event_ids,
                    ),
                    history_boundary_event_id=source_event_id,
                    visible_event_ids=visible_event_ids,
                    interactive_prompt_source_event_id=interactive_prompt_source_event_id,
                    member_display_names=room_member_display_names(room),
                    existing_event_id=ack_event_id,
                    interactive_span_id=interactive_span_id,
                    user_id=facts.run_requester_id,
                    response_envelope=self._interactive_selection_response_envelope(
                        target=response_target,
                        facts=facts,
                        source_event_id=source_event_id,
                        selected_value=selection.selected_value,
                    ),
                    matrix_run_metadata=self.deps.turn_store.build_run_metadata(selection_handled_turn),
                    prepare_source_turn=lambda history: self.deps.turn_store.prepare_pending_response_source(
                        target=response_target,
                        source_event_ids=selection_handled_turn.source_event_ids,
                        thread_history=history,
                    ),
                )
            except Exception as error:
                if ack_event_id is None:
                    raise
                response_event_id = await self._finalize_dispatch_failure(
                    target=response_target,
                    error=error,
                    handled_turn=selection_handled_turn,
                    existing_event_id=ack_event_id,
                )
                if response_event_id is not None:
                    await self._require_durable_interactive_selection(room.room_id, source_event_id)
                    return False
                raise self._interactive_selection_retry_error(source_event_id) from error
            fate = await self.deps.response_runner.generate_response(request)
            # A reply's records, a refused claim, or an approval owns the selection; any other ending leaves it here.
            if isinstance(fate, Owned):
                return True
            # No answer took the acknowledgement's reply, so end it rather than leave it saying it is still processing.
            await self.deps.delivery_gateway.settle_unclaimed_reply(pending_event_ids, source_deleted=False)
            return False

    async def _settle_missing_plugin_selection(self, source_event_id: str) -> bool:
        """A queued answer with no revision left to run must give up its source."""
        if await self.deps.read_selection(source_event_id) is not None:
            return False
        await self.deps.settle_dispatch_sources((source_event_id,))
        return True

    async def _interactive_selection_is_durably_terminal(self, room_id: str, source_event_id: str) -> bool:
        """Return whether the exact selection source is durably terminal.

        Two facts on purpose: the turn's rows are the agent's, the journal row
        this login's, and either can say yes without the other.
        """
        return await self.deps.turn_store.is_handled(
            room_id,
            source_event_id,
        ) or await self.deps.dispatch_source_is_terminal(source_event_id)

    async def _require_durable_interactive_selection(self, room_id: str, source_event_id: str) -> None:
        """Fail retryably until one selection source reaches durable terminal truth."""
        if await self._interactive_selection_is_durably_terminal(room_id, source_event_id):
            return
        raise self._interactive_selection_retry_error(source_event_id)

    @staticmethod
    def _interactive_selection_retry_error(source_event_id: str) -> RuntimeError:
        """Return the shared retry signal for a selection without terminal truth."""
        return RuntimeError(f"Interactive selection {source_event_id} has no durable terminal outcome")

    async def _finalize_dispatch_failure(
        self,
        *,
        target: MessageTarget,
        error: Exception,
        handled_turn: TurnRecord,
        existing_event_id: str,
    ) -> str | None:
        """Convert dispatch setup failures into a visible terminal message.

        A reply that owns ``existing_event_id`` shows the failure through its
        records, which settle the journal sources, record the turn answered,
        and own the notice until it is delivered. Otherwise nothing durable owns
        the notice, so it is sent directly and the turn records it as its answer.
        """
        info = log_reply_error(
            error,
            self.deps.agent_name,
            runtime_paths=self.deps.runtime_paths,
        )
        error_info = info.to_wire()
        error_text = info.plain_text
        if await self.deps.delivery_gateway.fail_reply_dispatch(
            existing_event_id,
            error_text,
            error_info=error_info,
        ):
            return existing_event_id
        response_event_id = await self.deps.delivery_gateway.send_text(
            SendTextRequest(
                provenance=UNRESTRICTED_OUTPUT,
                target=target,
                response_text=error_text,
                extra_content={
                    STREAM_STATUS_KEY: STREAM_STATUS_ERROR,
                    **build_terminal_note_ai_run_metadata_content("error", error_info=error_info),
                },
            ),
        )
        if response_event_id is not None:
            await self.deps.turn_store.record_responded_turn(
                canonicalize_turn_record(handled_turn, response_event_id=response_event_id),
                room_id=target.room_id,
            )
        return response_event_id
