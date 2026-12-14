"""Durable adoption and delivery of non-model Matrix responses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mindroom.background_tasks import run_coroutine_until_complete
from mindroom.constants import VISIBLE_ROUTER_VOICE_ECHO_KEY
from mindroom.delivery_gateway import SendTextRequest
from mindroom.matrix.provenance import UNRESTRICTED_OUTPUT, TurnOutput
from mindroom.matrix.room_history_reads import find_response_event_ids_via_room_messages
from mindroom.matrix_content_keys import STREAM_STATUS_COMPLETED, STREAM_STATUS_KEY, STREAM_STATUS_PENDING
from mindroom.model_selection import command_result_content_to_dict
from mindroom.response_sources import Unclaimed, UnclaimedReason
from mindroom.turn_record import canonicalize_turn_record
from mindroom.turn_restrictions import UNRESTRICTED
from mindroom.turn_store import SourcePreparation

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

    import nio
    import structlog

    from mindroom.delivery_gateway import DeliveryGateway
    from mindroom.event_journal.turn_rows import PendingTurn
    from mindroom.message_target import MessageTarget
    from mindroom.reply_scope import ReplyRuntime
    from mindroom.response_sources import SourceFate
    from mindroom.runtime_protocols import SupportsClientConfig
    from mindroom.turn_record import TurnRecord
    from mindroom.turn_restrictions import TurnRestrictions
    from mindroom.turn_store import TurnStore

__all__ = ["VisibleResponseReconciler", "VisibleResponseReconcilerDeps"]


@dataclass(frozen=True)
class VisibleResponseReconcilerDeps:
    """Collaborators for durable non-model response delivery."""

    runtime: SupportsClientConfig
    logger: structlog.stdlib.BoundLogger
    response_sender: str
    turn_store: TurnStore
    delivery_gateway: DeliveryGateway
    settle_ignored_sources: Callable[[tuple[str, ...]], Awaitable[None]]
    replies: ReplyRuntime


@dataclass
class VisibleResponseReconciler:
    """Own visible-event adoption around durable pending turns."""

    deps: VisibleResponseReconcilerDeps

    def _client(self) -> nio.AsyncClient:
        client = self.deps.runtime.client
        if client is None:
            msg = "Matrix client is not ready for visible response reconciliation"
            raise RuntimeError(msg)
        return client

    async def _recovered_response_event_id(
        self,
        handled_turn: TurnRecord,
        *,
        room_id: str,
    ) -> str | None:
        """Return the durable visible response owned by a replayed turn."""
        incomplete_records = [
            record
            for source_event_id in handled_turn.source_event_ids
            if (record := await self.deps.turn_store.get_turn_record(source_event_id)) is not None
            and not record.completed
        ]
        response_event_ids = {
            record.response_event_id for record in incomplete_records if record.response_event_id is not None
        }
        if len(response_event_ids) > 1:
            msg = "Recovered coalesced turn has conflicting visible response event IDs"
            raise RuntimeError(msg)

        def response_source_is_canonical(source: Mapping[str, Any]) -> bool:
            content = source.get("content")
            return not isinstance(content, dict) or content.get(VISIBLE_ROUTER_VOICE_ECHO_KEY) is not True

        def response_source_is_terminal(source: Mapping[str, Any]) -> bool:
            content = source.get("content")
            return (
                response_source_is_canonical(source)
                and isinstance(content, dict)
                and content.get(STREAM_STATUS_KEY) == STREAM_STATUS_COMPLETED
            )

        if response_event_ids:
            terminal_response_event_ids = set(
                await find_response_event_ids_via_room_messages(
                    self._client(),
                    room_id,
                    response_sender=self.deps.response_sender,
                    source_event_ids=handled_turn.source_event_ids,
                    response_source_filter=response_source_is_terminal,
                ),
            )
            if len(terminal_response_event_ids) > 1:
                msg = "Recovered turn has multiple terminal visible Matrix responses"
                raise RuntimeError(msg)
            if terminal_response_event_ids:
                recovered_response_event_id = next(iter(terminal_response_event_ids))
            else:
                recovered_response_event_id = next(iter(response_event_ids))
        else:
            response_event_ids = set(
                await find_response_event_ids_via_room_messages(
                    self._client(),
                    room_id,
                    response_sender=self.deps.response_sender,
                    source_event_ids=handled_turn.source_event_ids,
                    response_source_filter=response_source_is_canonical,
                ),
            )
            self.deps.logger.info(
                "dispatch_recovery_response_lookup",
                room_id=room_id,
                source_event_ids=handled_turn.source_event_ids,
                response_event_ids=sorted(response_event_ids),
            )
            if len(response_event_ids) > 1:
                msg = "Recovered turn has multiple visible Matrix responses"
                raise RuntimeError(msg)
            recovered_response_event_id = next(iter(response_event_ids), None)
        if recovered_response_event_id is not None:
            await self.deps.turn_store.record_placeholder(handled_turn, recovered_response_event_id)
        return recovered_response_event_id

    async def settle_source_events_ignored(self, handled_turn: TurnRecord) -> None:
        """Settle exact callback obligations without recording a turn."""
        await self.deps.settle_ignored_sources(handled_turn.source_event_ids)

    async def settle_superseded_turn(
        self,
        handled_turn: TurnRecord,
        *,
        on_unreplied_settled: Callable[[], None] | None = None,
    ) -> bool:
        """Discard a superseded replay unless the reply it would continue keeps it; return whether it was discarded."""
        # An existing reply's durable recovery proof commits before its cancellable Matrix cleanup.
        superseded = await self.deps.delivery_gateway.supersede_replay(handled_turn.source_event_ids)
        if superseded is not None:
            return superseded

        async def _settle_unreplied() -> None:
            await self.settle_source_events_ignored(handled_turn)
            if on_unreplied_settled is not None:
                on_unreplied_settled()

        await run_coroutine_until_complete(_settle_unreplied())
        return True

    async def settle_deleted_sources(self, pending_turn: PendingTurn, *, room_id: str) -> bool:
        """Settle what a deletion ended before a pending turn answers; return whether the caller must stop.

        Only the deleted sources settle while others survive, and the survivors
        answer as their own turn once the caller's claim releases.
        """
        deleted = pending_turn.deleted_sources
        if not deleted:
            return False
        source_event_ids = pending_turn.record.source_event_ids
        await self._settle_unclaimed(
            source_event_ids,
            SourcePreparation(
                invalid=tuple(event_id for event_id in source_event_ids if event_id in deleted),
                surviving=tuple(event_id for event_id in source_event_ids if event_id not in deleted),
            ),
            room_id=room_id,
        )
        return True

    async def settle_turn_fate(self, fate: SourceFate, handled_turn: TurnRecord, *, room_id: str) -> None:
        """Settle what a turn's response left of its sources; a turn declined before any reply is recorded first.

        An owned fate leaves the sources to the records that hold them.
        """
        if not isinstance(fate, Unclaimed):
            return
        if fate.reason is UnclaimedReason.DECLINED:
            await self.deps.turn_store.record_turn(handled_turn)
        await self._settle_unclaimed(handled_turn.source_event_ids, fate.preparation, room_id=room_id)

    async def _settle_unclaimed(
        self,
        own_sources: tuple[str, ...],
        preparation: SourcePreparation | None,
        *,
        room_id: str,
    ) -> None:
        """Settle the sources no reply took.

        Terminal sources found before any reply existed settle alone when others survive, and the survivors answer
        as their own turn once the caller's claim releases; otherwise the caller's own sources settle.
        """
        if preparation is not None and preparation.surviving:
            await self.deps.settle_ignored_sources(preparation.invalid)
            self.deps.turn_store.retry_when_claim_releases(room_id, preparation.surviving)
            return
        await self.deps.settle_ignored_sources(own_sources)

    async def deliver_recoverable_text(
        self,
        handled_turn: TurnRecord,
        *,
        target: MessageTarget,
        response_text: str,
        recovered_response_event_id: str | None,
        skip_mentions: bool = False,
    ) -> str | None:
        """Send and durably bind one non-model reply unless recovery already found it.

        The reply goes through the same outbox row a model answer uses, so a
        crashed send is resent. Call it once per turn: the outbox freezes a row
        at its first attempt and refuses a second send for the same turn. A
        send that is not a turn, such as a voice echo, builds its own
        ``SendTextRequest`` instead.
        """
        if recovered_response_event_id is not None:
            return recovered_response_event_id
        response_event_id = await self.deps.delivery_gateway.send_text(
            SendTextRequest(
                provenance=UNRESTRICTED_OUTPUT,
                target=target,
                response_text=response_text,
                extra_content=command_result_content_to_dict(handled_turn.command_result_extra_content),
                skip_mentions=skip_mentions,
                delivery_turn_id=handled_turn.anchor_event_id,
                delivery_turn_key=handled_turn.turn_key,
            ),
        )
        if response_event_id is not None:
            # A FINAL the outbox bound to this turn already completed it. One it could not bind, because the turn
            # moved room meanwhile, is found here by a replay that runs before the caller records the turn.
            await self.deps.turn_store.record_placeholder(handled_turn, response_event_id)
        return response_event_id

    async def deliver_selection_acknowledgement(
        self,
        handled_turn: TurnRecord,
        *,
        target: MessageTarget,
        response_text: str,
        delivery_turn_id: str,
        ai_run_content: Mapping[str, Any],
        turn_restrictions: TurnRestrictions = UNRESTRICTED,
    ) -> tuple[str | None, str | None]:
        """Send an interactive selection's acknowledgement, which creates the reply its answer then edits.

        Returns the acknowledgement's event and the span it created for the
        answer to adopt. A retry resolves to the row its first
        attempt recorded, so it neither sends nor creates a second reply.
        ``ai_run_content`` is the provisional run metadata naming the model the answer runs.
        """
        replies = self.deps.replies
        event_id = await self.deps.delivery_gateway.send_text(
            SendTextRequest(
                provenance=TurnOutput(turn_restrictions),
                target=target,
                response_text=response_text,
                # The answer edits this message, so clients show it working, and on which model, as they do a
                # Thinking placeholder.
                extra_content={STREAM_STATUS_KEY: STREAM_STATUS_PENDING, **ai_run_content},
                # A placeholder mentions no one.
                skip_mentions=True,
                reply_write=await replies.acknowledgement(
                    pending=tuple(dict.fromkeys((delivery_turn_id, *handled_turn.source_event_ids))),
                    logical=handled_turn.source_event_ids,
                    discovery=handled_turn.discovery_event_ids,
                    room_id=target.room_id,
                    thread_id=target.resolved_thread_id,
                    text=response_text,
                    turn_restrictions=turn_restrictions,
                ),
            ),
        )
        if event_id is None:
            return None, None
        # The answer adopts the acknowledgement's span until some span has run it.
        reply = await replies.store.replies.for_event(event_id)
        if reply is None:
            return event_id, None
        span = await replies.store.replies.span(reply.last_span_id)
        return event_id, span.span_id if span is not None and span.outcome is None else None

    async def prepare_visible_delivery_turn(
        self,
        handled_turn: TurnRecord,
        *,
        requester_id: str,
        target: MessageTarget,
    ) -> tuple[TurnRecord | None, str | None]:
        """Persist one non-model delivery intent and recover any visible event."""
        tracked_turn = self.deps.turn_store.attach_response_context(
            canonicalize_turn_record(
                handled_turn,
                requester_id=requester_id,
            ),
            history_scope=None,
            conversation_target=target,
        )
        pending_turn = await self.deps.turn_store.record_pending_turn(tracked_turn)
        if pending_turn is None or await self.settle_deleted_sources(pending_turn, room_id=target.room_id):
            return None, None
        recovered_response_event_id = (
            await self._recovered_response_event_id(pending_turn.record, room_id=target.room_id)
            if pending_turn.resumes_response
            else None
        )
        return pending_turn.record, recovered_response_event_id
