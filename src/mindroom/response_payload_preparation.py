"""Execution-side, under-lock assembly of one response request's payload.

Turn dispatch (:class:`~mindroom.turns.dispatch.TurnDispatcher`) builds a complete,
immutable :class:`ResponsePayloadPreparation` value and hands it to the
response runner inside the :class:`~mindroom.reply_turn.request.ResponseRequest`.
Once the runner owns the lifecycle lock and has refreshed thread history, it
calls :meth:`ResponsePayloadPreparer.prepare` to finish assembling the request,
and :meth:`ResponsePayloadPreparer.with_system_enrichment` before any turn runs its model.

Data crosses the seam as values, and the work runs here as a first-class named
step rather than as a closure back into turn dispatch.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol

from mindroom.attachments.ids import merge_attachment_ids
from mindroom.inbound_turn_normalizer import (
    BatchMediaAttachmentRequest,
    DispatchPayloadWithAttachmentsRequest,
)
from mindroom.matrix.agent_authored import carries_agent_authored_marker
from mindroom.matrix.client_visible_messages import latest_visible_sources
from mindroom.matrix.thread_history_result import ThreadHistoryResult
from mindroom.reply_turn.enrichment import (
    absent_mentioned_entities_items,
    personal_status_items,
    with_silent_schedule_delivery,
)
from mindroom.reply_turn.request import correlation_id_for_request
from mindroom.room_settings import room_instructions_item
from mindroom.thread_utils import unjoined_mentions_in_sources
from mindroom.timing import elapsed_ms_between, emit_elapsed_timing
from mindroom.turn_restrictions import TurnRestrictions
from mindroom.turns.facts import command_for, source_disposition_for

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence

    import nio
    import structlog

    from mindroom.dispatch_handoff import MediaDispatchEvent
    from mindroom.hooks.ingress import IngressHookRunner
    from mindroom.inbound_turn_normalizer import DispatchPayload, InboundTurnNormalizer
    from mindroom.ingress_validation import IngressValidator
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.reply_turn.request import ResponseRequest
    from mindroom.turn_policy import PreparedDispatch
    from mindroom.turn_record import SourceDisposition, SourceEventRevision

    class _CommitRoutedEdit(Protocol):
        def __call__(
            self,
            *,
            prompt: str,
            revision: SourceEventRevision,
            disposition: SourceDisposition | None,
        ) -> Awaitable[Mapping[str, Any] | None]: ...


__all__ = ["DispatchPayloadInputs", "ResponsePayloadPreparation", "ResponsePayloadPreparer"]

_STEER_CONTINUATION_LINE = (
    "Your previous reply was cut short by this message; carry on with the task, taking this message into account."
)


def _steered_follow_up_prompt(prompt: str) -> str:
    """Return the model's copy of a message that cut the agent's reply short, ending with the carry-on line.

    The line follows the message and its enrichment, as every model-only addition does, so the person's own text
    still opens the model's copy and is read once.
    """
    return f"{prompt.rstrip()}\n\n{_STEER_CONTINUATION_LINE}"


@dataclass(frozen=True)
class DispatchPayloadInputs:
    """Attachment and media inputs produced by ingress for one response payload.

    These live for the duration of one dispatch and are never written down.
    The durable copy of a turn's media is the journal's own pending row, which
    is what a replay after a crash rebuilds the media event from, so recording
    a second copy alongside the turn would duplicate attachment key material
    into a file that outlives the work it belongs to.
    """

    message_attachment_ids: tuple[str, ...]
    trusted_attachment_ids: tuple[str, ...]
    media_events: tuple[MediaDispatchEvent, ...]
    raw_audio_fallback: bool = False
    voice_transcript: bool = False

    @property
    def has_media(self) -> bool:
        """Return whether these inputs contain media, even if the model eventually omits it."""
        return bool(
            self.media_events or self.message_attachment_ids or self.trusted_attachment_ids or self.raw_audio_fallback,
        )


@dataclass(frozen=True)
class ResponsePayloadPreparation:
    """Immutable ingress inputs for the under-lock payload-assembly step.

    Everything here is a value captured at dispatch time. The only input that
    is *not* carried is the model-facing thread history, which the runner
    refreshes after acquiring the lifecycle lock and supplies through
    ``ResponseRequest.thread_history``.
    """

    dispatch: PreparedDispatch
    room: nio.MatrixRoom
    prompt: str
    action_kind: str
    payload_inputs: DispatchPayloadInputs
    target_member_names: tuple[str, ...] | None
    dispatch_started_at: float
    context_ready_monotonic: float
    # A route's ``ROUTE_REVISION_KEY`` as it arrived: which edit of its lone message its prompt is.
    routed_revision: Any = None
    human_route: bool = False
    commit_routed_edit: _CommitRoutedEdit | None = None
    on_model_response_selected: Callable[[], Awaitable[None]] | None = None
    select_team_mode: bool = False


@dataclass
class ResponsePayloadPreparer:
    """Assemble the final payload for one response request under the lock."""

    normalizer: InboundTurnNormalizer
    ingress_hook_runner: IngressHookRunner
    agent_name: str
    logger: structlog.stdlib.BoundLogger
    ingress: IngressValidator

    async def refresh_route(self, request: ResponseRequest) -> ResponseRequest:
        """Select the same authorized revision for the prompt and disposition before choosing a response path."""
        preparation = request.payload_preparation
        assert preparation is not None
        deps = self.normalizer.deps
        runtime = deps.runtime
        route_ids = request.prompt_source_event_ids
        sources = await latest_visible_sources(runtime.client, request.room_id, route_ids, request.thread_history)
        if len(route_ids) == 1 and (source := sources.get(route_ids[0])) is not None:
            revision = (source.edited_timestamp or 0, source.latest_event_id)
            selected = preparation.routed_revision
            read = (
                tuple(selected)
                if isinstance(selected, list) and [type(part) for part in selected] == [int, str]
                else (0, "")
            )
            if revision < read:
                sources.clear()  # Never describe stale mentions beside the newer text the steward supplied.
            elif source.edited_timestamp and revision > read and source.content.get("msgtype") == "m.text":
                request, preparation = await self._with_routed_edit(request, preparation, source, revision)
        dispatch = preparation.dispatch
        unjoined = unjoined_mentions_in_sources(sources.values(), preparation.room, runtime.config, deps.runtime_paths)
        return replace(
            request,
            routed_requester_reply=preparation.human_route and self._is_routed_requester_reply(request, sources),
            payload_preparation=replace(
                preparation,
                dispatch=replace(
                    dispatch,
                    context=replace(dispatch.context, unjoined_mentioned_agents=unjoined),
                ),
            ),
        )

    def _is_routed_requester_reply(
        self,
        request: ResponseRequest,
        sources: Mapping[str, ResolvedVisibleMessage],
    ) -> bool:
        # The hidden event authenticates the handoff, not the authorship of its prompt.
        if not sources or len(sources) != len(request.prompt_source_event_ids):
            return False
        for source in sources.values():
            if carries_agent_authored_marker(source.content):
                return False
            facts = self.ingress.classify_source(source.sender, {"content": source.content}, room_id=request.room_id)
            if (
                not facts.origin._human_authored
                or facts.run_requester_id != request.response_envelope.requester_id
                or facts.aimed_at_owner
                or command_for(facts, source.body) is not None
                or source_disposition_for(facts, source.body) is not None
            ):
                return False
        return True

    async def _with_routed_edit(
        self,
        request: ResponseRequest,
        preparation: ResponsePayloadPreparation,
        source: ResolvedVisibleMessage,
        revision: SourceEventRevision,
    ) -> tuple[ResponseRequest, ResponsePayloadPreparation]:
        if carries_agent_authored_marker(source.content):
            return request, preparation
        facts = self.ingress.classify_source(source.sender, {"content": source.content}, room_id=request.room_id)
        if (
            facts.run_requester_id != request.response_envelope.requester_id
            or facts.acts_for_requester
            or (preparation.human_route and not facts.physical_sender_is_human)
        ):
            return request, preparation
        disposition = source_disposition_for(facts, source.body) if preparation.human_route else None
        metadata = request.matrix_run_metadata
        if preparation.commit_routed_edit is not None:
            metadata = await preparation.commit_routed_edit(
                prompt=source.body,
                revision=revision,
                disposition=disposition,
            )
        dispatch = preparation.dispatch
        return (
            replace(
                request,
                prompt=source.body,
                mention_names=facts.mention_names,
                disposition=disposition,
                response_envelope=replace(request.response_envelope, body=source.body),
                current_prompt_is_structured=False,
                matrix_run_metadata=metadata,
            ),
            replace(
                preparation,
                prompt=source.body,
                dispatch=replace(dispatch, envelope=replace(dispatch.envelope, body=source.body)),
            ),
        )

    async def prepare(self, request: ResponseRequest) -> ResponseRequest:
        """Return ``request`` with its payload built from refreshed history.

        The runner has already refreshed ``request.thread_history`` and verified
        that ``request.payload_preparation`` is set before calling this.
        """
        preparation = request.payload_preparation
        assert preparation is not None
        pipeline_timing = request.pipeline_timing
        if pipeline_timing is not None:
            pipeline_timing.mark("response_payload_start")

        # Claiming a replay may have tightened the envelope with its saved reply denials.
        dispatch = preparation.dispatch
        restrictions = TurnRestrictions.combine(
            (dispatch.envelope.origin.restrictions, request.response_envelope.origin.restrictions),
        )
        if restrictions != dispatch.envelope.origin.restrictions:
            dispatch = replace(
                dispatch,
                envelope=replace(
                    dispatch.envelope,
                    origin=replace(dispatch.envelope.origin, restrictions=restrictions),
                ),
            )
        deps = self.normalizer.deps
        runtime = deps.runtime
        absent_items = absent_mentioned_entities_items(
            dispatch.context.unjoined_mentioned_agents,
            envelope=dispatch.envelope,
            config=runtime.config,
            runtime_paths=deps.runtime_paths,
            membership_index=runtime.agent_reply_memberships,
        )
        payload = await self._build_payload(preparation, thread_history=request.thread_history)

        prepared_payload = await self.ingress_hook_runner.apply_message_enrichment(
            dispatch,
            payload,
            target_entity_name=self.agent_name,
            target_member_names=preparation.target_member_names,
            turn_id=request.turn_id,
        )
        model_prompt = prepared_payload.payload.model_prompt
        if preparation.dispatch.stopped_reply:
            # The message ended the running reply, or arrived while its final text was written; the model carries on.
            model_prompt = _steered_follow_up_prompt(
                model_prompt if model_prompt is not None else prepared_payload.payload.prompt,
            )
        payload_ready_monotonic = time.monotonic()
        if pipeline_timing is not None:
            pipeline_timing.mark("response_payload_ready")
        self._log_dispatch_latency(
            preparation,
            payload_ready_monotonic=payload_ready_monotonic,
            thread_history=request.thread_history,
        )
        return replace(
            request,
            prompt=prepared_payload.payload.prompt,
            model_prompt=model_prompt,
            media=prepared_payload.payload.media,
            attachment_ids=tuple(prepared_payload.payload.attachment_ids or ()),
            response_envelope=replace(
                prepared_payload.envelope,
                _trusted_attachment_ids=tuple(
                    attachment_id
                    for attachment_id in preparation.payload_inputs.trusted_attachment_ids
                    if attachment_id in (payload.attachment_ids or ())
                ),
            ),
            transient_enrichment_items=(
                *request.transient_enrichment_items,
                *absent_items,
                *prepared_payload.transient_enrichment_items,
            ),
            requires_model_history_refresh=False,
            payload_preparation=None,
        )

    async def prepare_selection(self, request: ResponseRequest) -> ResponseRequest:
        """Build a selection's attachment context from the refreshed thread that asked the question."""
        target = request.response_envelope.target
        payload = await self.normalizer.build_dispatch_payload_with_attachments(
            DispatchPayloadWithAttachmentsRequest(
                room_id=target.room_id,
                prompt=request.prompt,
                current_attachment_ids=[],
                thread_id=request.selection_thread_id,
                media_thread_id=target.resolved_thread_id,
                thread_history=request.thread_history,
            ),
        )
        attachment_ids = tuple(payload.attachment_ids or ())
        return replace(
            request,
            prompt=payload.prompt,
            model_prompt=payload.model_prompt,
            attachment_ids=attachment_ids or None,
            response_envelope=replace(request.response_envelope, attachment_ids=attachment_ids),
        )

    async def with_system_enrichment(
        self,
        request: ResponseRequest,
        *,
        target_member_names: tuple[str, ...] | None,
    ) -> ResponseRequest:
        """Return ``request`` with what its ``system:enrich`` hooks and the room's ``agent_instructions`` add.

        It also gets the status of the person who started the turn.
        ``target_member_names`` names a team turn's members and is None for an agent turn.
        """
        hook_coro = self.ingress_hook_runner.apply_system_enrichment(
            request.response_envelope,
            correlation_id=correlation_id_for_request(request),
            target_entity_name=self.agent_name,
            target_member_names=target_member_names,
            turn_id=request.turn_id,
        )
        hook_context = self.ingress_hook_runner.hook_context
        runtime = hook_context.runtime
        if runtime.client is not None:
            items, instructions_item = await asyncio.gather(
                hook_coro,
                room_instructions_item(runtime.client, request.room_id, runtime.config),
            )
        else:
            items, instructions_item = await hook_coro, None
        hook_items, caller_items = (
            tuple(item for item in group if item.key != "room_instructions")
            for group in (items, request.system_enrichment_items)
        )
        volatile = tuple(item for item in hook_items if item.cache_policy == "volatile")
        system_items = (*(item for item in hook_items if item.cache_policy == "stable"), *caller_items)
        if instructions_item is not None:
            system_items = (*system_items, instructions_item)
        status_items = personal_status_items(
            request.response_envelope,
            entity_name=self.agent_name,
            config=runtime.config,
            runtime_paths=hook_context.runtime_paths,
        )
        return replace(
            request,
            system_enrichment_items=system_items,
            transient_enrichment_items=(*request.transient_enrichment_items, *status_items, *volatile),
            member_enrichment_items=(
                with_silent_schedule_delivery(volatile, request.response_envelope)
                if target_member_names is not None
                else ()
            ),
        )

    async def _build_payload(
        self,
        preparation: ResponsePayloadPreparation,
        *,
        thread_history: Sequence[ResolvedVisibleMessage],
    ) -> DispatchPayload:
        """Register batch media and merge attachment context into one payload."""
        dispatch = preparation.dispatch
        payload_inputs = preparation.payload_inputs
        room_id = dispatch.target.room_id
        media_thread_id = dispatch.target.resolved_thread_id
        payload_builder_started = time.monotonic()
        payload_builder_outcome = "failed"
        try:
            media_attachment_ids: list[str] = []
            fallback_images = None
            if payload_inputs.media_events:
                media_result = await self.normalizer.register_batch_media_attachments(
                    BatchMediaAttachmentRequest(
                        room_id=room_id,
                        thread_id=media_thread_id,
                        media_events=list(payload_inputs.media_events),
                    ),
                )
                media_attachment_ids = media_result.attachment_ids
                fallback_images = media_result.fallback_images
            payload = await self.normalizer.build_dispatch_payload_with_attachments(
                DispatchPayloadWithAttachmentsRequest(
                    room_id=room_id,
                    prompt=preparation.prompt,
                    current_attachment_ids=merge_attachment_ids(
                        list(payload_inputs.message_attachment_ids),
                        media_attachment_ids,
                    ),
                    trusted_current_attachment_ids=list(payload_inputs.trusted_attachment_ids),
                    thread_id=dispatch.context.thread_id,
                    media_thread_id=media_thread_id,
                    thread_history=thread_history,
                    fallback_images=fallback_images,
                    raw_audio_fallback=payload_inputs.raw_audio_fallback,
                    voice_transcript=payload_inputs.voice_transcript,
                ),
            )
            payload_builder_outcome = "success"
            return payload
        finally:
            emit_elapsed_timing(
                "response_payload.builder",
                payload_builder_started,
                room_id=room_id,
                thread_id=media_thread_id,
                outcome=payload_builder_outcome,
            )

    def _log_dispatch_latency(
        self,
        preparation: ResponsePayloadPreparation,
        *,
        payload_ready_monotonic: float,
        thread_history: Sequence[ResolvedVisibleMessage],
    ) -> None:
        """Emit startup latency metrics for one dispatch that will respond."""
        latency_event_data: dict[str, str | float | int | bool] = {
            "event_id": preparation.dispatch.envelope.source_event_id,
            "action_kind": preparation.action_kind,
            "context_hydration_ms": elapsed_ms_between(
                preparation.dispatch_started_at,
                preparation.context_ready_monotonic,
            ),
            "payload_hydration_ms": elapsed_ms_between(
                preparation.context_ready_monotonic,
                payload_ready_monotonic,
            ),
            "startup_total_ms": elapsed_ms_between(
                preparation.dispatch_started_at,
                payload_ready_monotonic,
            ),
        }
        if isinstance(thread_history, ThreadHistoryResult):
            latency_event_data.update(thread_history.diagnostics)
        self.logger.info("Response startup latency", **latency_event_data)
