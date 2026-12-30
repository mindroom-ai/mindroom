"""Coalesced dispatch batch construction."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple

from mindroom.attachments.ids import merge_attachment_ids
from mindroom.dispatch_handoff import (
    DispatchPayloadMetadata,
    MediaDispatchEvent,
    PreparedIngress,
    dispatch_prompt_for_event,
    payload_metadata_from_source,
)
from mindroom.dispatch_source import (
    IMAGE_SOURCE_KIND,
    MEDIA_SOURCE_KIND,
    VOICE_SOURCE_KIND,
    source_kind_bypasses_coalescing,
)
from mindroom.logging_config import get_logger
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.member_display_names import room_member_display_names
from mindroom.matrix.segmented_messages import SEGMENT_COUNT_KEY
from mindroom.matrix_content_keys import DURABLE_DELIVERY_ID_KEY, ROUTE_DISPOSITION_KEY, ROUTE_REVISION_KEY
from mindroom.mid_turn import MidTurnMode, coalesced_mid_turn_mode
from mindroom.model_selection import THREAD_MODEL_CONTENT_KEY, parse_thread_model_choice
from mindroom.prompt_message_tags import render_msg_tag
from mindroom.timestamp_formatting import normalize_timestamp_ms
from mindroom.turn_record import SourceDisposition, SourceEventMetadata, TurnRecord
from mindroom.turn_restrictions import TurnRestrictions
from mindroom.turns.facts import command_for, source_disposition_for

from .policy import submission_address, submission_groups, submission_marker

if TYPE_CHECKING:
    import nio

    from mindroom.commands.parsing import Command
    from mindroom.model_selection import ThreadModelChoice
    from mindroom.response_lifecycle import QueuedHumanNoticeReservation
    from mindroom.thread_utils import RoomMentionAnalysis
    from mindroom.turn_store import TurnClaim
    from mindroom.turns.facts import IngressFacts, RunIdentity
    from mindroom.turns.interactive_selection import InteractiveSelectionDispatch

__all__ = [
    "CoalescingKey",
    "CoalescingOwner",
    "PendingEvent",
    "PreparedTurn",
    "RequesterCoalescingOwner",
    "TimestampFormatter",
    "active_follow_up_coalescing_key",
    "build_prepared_turn",
    "coalesced_prompt",
    "coalescing_owner_log_label",
    "is_active_follow_up_coalescing_key",
    "pending_event_addressing",
    "requester_coalescing_key",
    "split_reply_segment",
    "tagged_coalesced_prompt",
]

logger = get_logger(__name__)


@dataclass(frozen=True)
class RequesterCoalescingOwner:
    """Batching owner for one effective requester's own burst."""

    requester_user_id: str


@dataclass(frozen=True)
class _ActiveFollowUpCoalescingOwner:
    """Batching owner for follow-ups queued behind an active response."""


type CoalescingOwner = RequesterCoalescingOwner | _ActiveFollowUpCoalescingOwner


class CoalescingKey(NamedTuple):
    """Batching scope for one owner in one room or thread."""

    room_id: str
    thread_id: str | None
    owner: CoalescingOwner


type TimestampFormatter = Callable[[float | None], str | None]


def requester_coalescing_key(room_id: str, thread_id: str | None, requester_user_id: str) -> CoalescingKey:
    """Return the canonical coalescing key for one effective requester's own burst."""
    return CoalescingKey(room_id, thread_id, RequesterCoalescingOwner(requester_user_id))


def active_follow_up_coalescing_key(room_id: str, thread_id: str | None) -> CoalescingKey:
    """Return the target-scoped key for follow-ups queued behind an active response."""
    return CoalescingKey(room_id, thread_id, _ActiveFollowUpCoalescingOwner())


def is_active_follow_up_coalescing_key(key: CoalescingKey) -> bool:
    """Return whether a coalescing key is target-scoped for an active response."""
    return isinstance(key.owner, _ActiveFollowUpCoalescingOwner)


def coalescing_owner_log_label(owner: CoalescingOwner) -> str:
    """Return the stable log and task-name label for one coalescing owner."""
    if isinstance(owner, RequesterCoalescingOwner):
        return owner.requester_user_id
    return "active_follow_up"


@dataclass
class PendingEvent:
    """One queued prepared ingress, its admission-time provenance, and what the queue owns for it until it dispatches.

    Besides the event and its facts, the wrapper carries the queue's own state:
    enqueue timing, the turn claim and queued notice ingress moved into it, and
    an interactive selection's work.
    """

    event: PreparedIngress
    room: nio.MatrixRoom
    facts: IngressFacts
    mention_analysis: RoomMentionAnalysis | None = None
    # An address the sender can use outside the room, not a change to room-relative eligibility.
    off_room_address: bool = False
    enqueue_time: float = field(default_factory=time.time)
    text_debounce_seconds: float = 0.0
    claim: TurnClaim | None = None
    notice: QueuedHumanNoticeReservation | None = None
    selection: InteractiveSelectionDispatch | None = None
    refresh_submission_notice: Callable[[PendingEvent, PendingEvent], bool] | None = None

    def close(self) -> None:
        """Release this event's claim and queued notice when it will not dispatch; idempotent."""
        if self.claim is not None:
            self.claim.release()
        if self.notice is not None:
            self.notice.release()


@dataclass(frozen=True)
class PreparedTurn:
    """One logical turn produced by a coalescing-gate flush."""

    room: nio.MatrixRoom
    event: PreparedIngress
    # The batch's provenance: its latest event's sender and requester evidence with the batch source kind.
    facts: IngressFacts
    # The command the turn's text runs as; a turn of several sources has none.
    command: Command | None
    thread_model_choice: ThreadModelChoice | None
    handled_turn: TurnRecord
    # The gate's batching scope; a key without a thread is a room-level conversation.
    coalescing_key: CoalescingKey
    # Whether any of the batch's events queued behind its conversation's running response.
    active_follow_up: bool
    # Whether a direct Steer or a mid-turn judgment stopped a reply for this batch.
    stopped_reply: bool
    # Whether a send that stopped the reply is itself unaddressed.
    unaddressed_stop: bool
    payload: DispatchPayloadMetadata
    current_prompt_is_structured: bool
    media_events: tuple[MediaDispatchEvent, ...]
    # The batch's per-event claims (replaced by dispatch) and queued notices (held across pre-lock
    # preparation until lock acquisition, or released if dispatch exits before taking the lock).
    claims: tuple[TurnClaim, ...]
    notices: tuple[QueuedHumanNoticeReservation, ...]
    selection: InteractiveSelectionDispatch | None
    # The queued notices of follow-ups still waiting behind this batch when it flushed, which dispatch
    # disarms when this batch starts dispatch so they never signal this turn.
    # Only a batch of an active response's follow-ups has any.
    queued_follow_up_notices: tuple[QueuedHumanNoticeReservation, ...]
    # Whether this turn's queue still holds a run other than the given run identity's own messages for this
    # agent. A live read, not a snapshot: dispatch asks after awaiting its context, and a message admitted
    # meanwhile counts.
    queues_other_run: Callable[[RunIdentity], bool]
    # A live lookup of a newer queued close's effective address, when the queue knows it.
    queued_submission_for_another: Callable[[str], bool | None] | None = None
    # Detaches this batch's notices from its PendingEvents once a detached response task owns them,
    # so gate cancellation closing the segment cannot release notices still waiting on the lock.
    detach_notices: Callable[[], None] = field(default=lambda: None, compare=False)
    # Combined composer mid-turn mode of the batch for lock-race notice registration.
    mid_turn_mode: MidTurnMode = MidTurnMode.AUTO


_COALESCED_MESSAGES_INTRO = (
    "The user sent the following messages in quick succession. Treat them as one turn and respond once:"
)
_QUEUED_MESSAGES_INTRO = (
    "Messages arrived while the previous response was still running. "
    "They are in chat timeline order. Respond once to the combined context:"
)


def _messages_envelope(*, intro: str, tag: str, rendered_messages: str) -> str:
    """Wrap rendered <msg> tags in one labeled container under a shared preamble."""
    return f"{intro}\n\n<{tag}>\n{rendered_messages}\n</{tag}>"


def coalesced_prompt(message_bodies: list[str]) -> str:
    """Return the single prompt text used to dispatch one coalesced turn."""
    if len(message_bodies) == 1:
        return message_bodies[0]
    combined_body = "\n".join(message_bodies)
    return f"{_COALESCED_MESSAGES_INTRO}\n\n{combined_body}"


def _format_event_timestamp(
    raw_timestamp_ms: object,
    timestamp_formatter: TimestampFormatter | None,
) -> str | None:
    """Render one raw event timestamp via the formatter, or None when unavailable."""
    if timestamp_formatter is None:
        return None
    return timestamp_formatter(normalize_timestamp_ms(raw_timestamp_ms))


def _tagged_pending_message(
    pending_event: PendingEvent,
    *,
    timestamp_formatter: TimestampFormatter | None,
    member_display_names: Mapping[str, str],
) -> str:
    event = pending_event.event
    facts = pending_event.facts
    # Whom the source speaks as: its author when an entity wrote it for the requester, else the requester.
    sender = facts.physical_sender if facts.acts_for_requester else facts.run_requester_id
    return render_msg_tag(
        sender=sender,
        body=dispatch_prompt_for_event(event),
        event_id=event.event_id,
        ts=_format_event_timestamp(event.server_timestamp, timestamp_formatter),
        display_name=member_display_names.get(sender),
    )


def _rendered_pending_messages(
    pending_events: list[PendingEvent],
    *,
    timestamp_formatter: TimestampFormatter | None,
) -> str:
    # Every event in one batch shares the coalescing key's room.
    member_display_names = room_member_display_names(pending_events[-1].room)
    return "\n".join(
        _tagged_pending_message(
            pending_event,
            timestamp_formatter=timestamp_formatter,
            member_display_names=member_display_names,
        )
        for pending_event in pending_events
    )


def _active_follow_up_prompt(
    pending_events: list[PendingEvent],
    *,
    timestamp_formatter: TimestampFormatter | None,
) -> str:
    return _messages_envelope(
        intro=_QUEUED_MESSAGES_INTRO,
        tag="queued_messages",
        rendered_messages=_rendered_pending_messages(pending_events, timestamp_formatter=timestamp_formatter),
    )


def _tagged_coalesced_prompt(
    ordered_pending_events: list[PendingEvent],
    *,
    timestamp_formatter: TimestampFormatter,
) -> str:
    return _messages_envelope(
        intro=_COALESCED_MESSAGES_INTRO,
        tag="messages",
        rendered_messages=_rendered_pending_messages(ordered_pending_events, timestamp_formatter=timestamp_formatter),
    )


def tagged_coalesced_prompt(
    source_event_ids: list[str] | tuple[str, ...],
    source_event_prompts: dict[str, str],
    source_event_metadata: dict[str, SourceEventMetadata],
    *,
    timestamp_formatter: TimestampFormatter,
    member_display_names: Mapping[str, str],
) -> str | None:
    """Render a persisted coalesced turn with the same model-facing message tags."""
    rendered_messages: list[str] = []
    for source_event_id in source_event_ids:
        prompt = source_event_prompts.get(source_event_id)
        metadata = source_event_metadata.get(source_event_id)
        if prompt is None or metadata is None:
            return None
        rendered_messages.append(
            render_msg_tag(
                sender=metadata.sender,
                body=prompt,
                event_id=source_event_id,
                ts=timestamp_formatter(metadata.timestamp_ms),
                display_name=member_display_names.get(metadata.sender),
            ),
        )
    return _messages_envelope(
        intro=_COALESCED_MESSAGES_INTRO,
        tag="messages",
        rendered_messages="\n".join(rendered_messages),
    )


@dataclass(frozen=True)
class _CoalescedPromptRendering:
    """One coalesced turn's model prompt and whether it carries trusted message tags."""

    prompt: str
    is_structured: bool


def _render_coalesced_prompt(
    ordered_pending_events: list[PendingEvent],
    *,
    active_follow_up: bool,
    timestamp_formatter: TimestampFormatter | None,
) -> _CoalescedPromptRendering:
    """Render the coalesced prompt and its structured-ness from one branch decision."""
    if len(ordered_pending_events) > 1:
        if active_follow_up:
            return _CoalescedPromptRendering(
                _active_follow_up_prompt(ordered_pending_events, timestamp_formatter=timestamp_formatter),
                is_structured=True,
            )
        if timestamp_formatter is not None:
            return _CoalescedPromptRendering(
                _tagged_coalesced_prompt(ordered_pending_events, timestamp_formatter=timestamp_formatter),
                is_structured=True,
            )
    return _CoalescedPromptRendering(
        coalesced_prompt([dispatch_prompt_for_event(pending_event.event) for pending_event in ordered_pending_events]),
        is_structured=False,
    )


def _batch_payload_metadata(
    pending_events: list[PendingEvent],
    addresses: list[PendingEvent],
) -> DispatchPayloadMetadata:
    """Aggregate canonical per-event payload metadata for one prepared turn.

    Mentions come from each unmarked event and the effective address of each marked send.
    Trusted events that skip mentions contribute no mention sources.
    """
    event_metadata = [
        payload_metadata_from_source(
            pending_event.event.source,
            trust_internal_metadata=pending_event.event.payload_trusted or pending_event.facts.sender_is_managed,
            media_caption=(
                dispatch_prompt_for_event(pending_event.event) if pending_event.event.raw_event is not None else None
            ),
        )
        for pending_event in pending_events
    ]
    address_ids = {id(address) for address in addresses}
    return DispatchPayloadMetadata(
        attachment_ids=tuple(
            merge_attachment_ids(*(list(metadata.attachment_ids or ()) for metadata in event_metadata)),
        ),
        original_sender=next(
            (metadata.original_sender for metadata in event_metadata if metadata.original_sender is not None),
            None,
        ),
        raw_audio_fallback=any(metadata.raw_audio_fallback is True for metadata in event_metadata),
        voice_transcript=any(metadata.voice_transcript is True for metadata in event_metadata),
        mention_sources=tuple(
            content
            for pending, metadata in zip(pending_events, event_metadata, strict=True)
            if id(pending) in address_ids
            for content in metadata.mention_sources or ()
        ),
        off_room_address=any(address.off_room_address for address in addresses),
    )


_SOURCE_KIND_PRIORITY: dict[str, int] = {
    VOICE_SOURCE_KIND: 0,
    IMAGE_SOURCE_KIND: 1,
    MEDIA_SOURCE_KIND: 2,
}


def pending_event_addressing(pending_event: PendingEvent) -> bool | None:
    """Return whether one queued event is for another participant; ``None`` when a later event of its send says that.

    An unmarked upload can leave it to its caption; marked sends instead project their address across their parts.
    A message for another participant must not share a batch with one for this agent: the agent would skip both.
    """
    event = pending_event.event
    if event.for_another_participant is None:
        return None if event.raw_event is not None else False
    return event.for_another_participant


class _SplitReplySegment(NamedTuple):
    """One segment of a managed sender's reply: the reply's delivery identity, and the count its first segment declares."""

    delivery: Mapping[str, object]
    count: int | None


def split_reply_segment(pending_event: PendingEvent) -> _SplitReplySegment | None:
    """Return a managed sender's text as a segment of its reply, or None for anyone else's message or an upload."""
    content = pending_event.event.source.get("content")
    if (
        pending_event.facts.sender_entity_name is None
        or pending_event.event.raw_event is not None
        or not isinstance(content, Mapping)
        or not isinstance(delivery := content.get(DURABLE_DELIVERY_ID_KEY), Mapping)
    ):
        return None
    count = content.get(SEGMENT_COUNT_KEY)
    return _SplitReplySegment(delivery, count if type(count) is int and count > 1 else None)


def _batch_facts(ordered_pending_events: list[PendingEvent]) -> IngressFacts:
    """Reduce the batch's per-event facts to the facts the whole turn dispatches with.

    Sender, requester evidence, and target come from the latest event; the source
    kind is the highest-priority modality (voice, then image, then media); the
    first relayed original sender applies; the deepest hook chain counts. Every
    event contributes its restrictions. A batch runs as one requester and one
    hook, so a mix of either is a gate bug.
    """
    latest = ordered_pending_events[-1].facts
    if len({pending_event.facts.run_identity for pending_event in ordered_pending_events}) != 1:
        msg = "Coalesced batch carried multiple requesters"
        raise ValueError(msg)
    hook_sources = {event.facts.hook_source for event in ordered_pending_events if event.facts.hook_source is not None}
    if len(hook_sources) > 1:
        msg = "Coalesced batch carried multiple hook sources"
        raise ValueError(msg)
    relayed = next((event.facts for event in ordered_pending_events if event.facts.original_sender is not None), latest)
    return replace(
        latest,
        source_kind=min(
            (event.facts.source_kind for event in ordered_pending_events),
            key=lambda source_kind: _SOURCE_KIND_PRIORITY.get(source_kind, 999),
        ),
        original_sender=relayed.original_sender,
        original_sender_is_human=relayed.original_sender_is_human,
        _mixed_authorship=not all(
            event.facts.physical_sender == latest.physical_sender and event.facts.origin._human_authored
            for event in ordered_pending_events
        ),
        hook_source=next(iter(hook_sources), None),
        automation_origin=next(
            (event.facts.automation_origin for event in ordered_pending_events if event.facts.automation_origin),
            None,
        ),
        message_received_depth=max(event.facts.message_received_depth for event in ordered_pending_events),
        restrictions=TurnRestrictions.combine(event.facts.restrictions for event in ordered_pending_events),
    )


def _batch_source_event_prompts(ordered_pending_events: list[PendingEvent]) -> dict[str, str]:
    return {
        pending_event.event.event_id: dispatch_prompt_for_event(pending_event.event)
        for pending_event in ordered_pending_events
    }


def _source_disposition(pending: PendingEvent, prompt: str) -> SourceDisposition | None:
    if pending.facts.human_route:
        return SourceDisposition.from_value(pending.event.source["content"].get(ROUTE_DISPOSITION_KEY))
    return source_disposition_for(pending.facts, prompt)


def _batch_source_event_metadata(ordered_pending_events: list[PendingEvent]) -> dict[str, SourceEventMetadata]:
    return {
        pending_event.event.event_id: SourceEventMetadata(
            sender=pending_event.facts.run_requester_id,
            timestamp_ms=normalize_timestamp_ms(pending_event.event.server_timestamp),
            discovery_event_id=pending_event.facts.discovery_event_id,
            speaker=pending_event.facts.physical_sender if pending_event.facts.acts_for_requester else None,
        )
        for pending_event in ordered_pending_events
    }


def _batch_thread_model_choice(events: list[PendingEvent]) -> ThreadModelChoice | None:
    """Read the latest opening pick from a direct source, not from an edit or relay."""
    for pending in reversed(events):
        content = pending.event.source.get("content")
        if not isinstance(content, Mapping) or THREAD_MODEL_CONTENT_KEY not in content:
            continue
        if EventInfo.from_event(pending.event.source).is_edit:
            continue
        if pending.facts.sender_is_managed or pending.facts.acts_for_requester:
            logger.info(
                "Ignoring root thread model choice",
                event_id=pending.event.event_id,
                reason="managed_or_proxied_source",
            )
            continue
        choice = parse_thread_model_choice(content)
        if choice is None:
            logger.info("Ignoring root thread model choice", event_id=pending.event.event_id, reason="malformed")
        # A newer malformed choice must not silently fall back to an older pick.
        return choice
    return None


def _submission_mid_turn_mode(tail: PendingEvent, address: PendingEvent) -> MidTurnMode:
    if (marker := submission_marker(tail)) is not None and marker.more:
        return MidTurnMode.QUEUE
    mode = tail.facts.mid_turn_mode(tail.event)
    # A steward's handoff must not turn a send for an absent agent into a Steer for its substitute.
    return MidTurnMode.QUEUE if mode is MidTurnMode.STEER and address.off_room_address else mode


def build_prepared_turn(
    key: CoalescingKey,
    pending_events: list[PendingEvent],
    *,
    queues_other_run: Callable[[RunIdentity], bool],
    queued_submission_for_another: Callable[[str], bool | None] | None = None,
    queued_follow_up_notices: tuple[QueuedHumanNoticeReservation, ...] = (),
    timestamp_formatter: TimestampFormatter | None = None,
) -> PreparedTurn:
    """Build the logical turn represented by one coalescing-gate flush."""
    ordered_pending_events = list(pending_events)
    groups = submission_groups(ordered_pending_events, pending_event=lambda pending: pending)
    addresses = [submission_address(group) for group in groups]
    stopped = [any(part.notice is not None and part.notice.stopped_reply for part in group) for group in groups]
    primary_pending_event = ordered_pending_events[-1]
    # A turn that ends inside a split reply answers that reply: its first segment carries the mentions and the reply
    # it finishes.
    if (tail := split_reply_segment(primary_pending_event)) is not None:
        primary_pending_event = next(
            (
                event
                for event in ordered_pending_events
                if (segment := split_reply_segment(event)) is not None
                and segment.count is not None
                and segment.delivery == tail.delivery
            ),
            primary_pending_event,
        )
    active_follow_up = any(pending_event.event.active_follow_up for pending_event in ordered_pending_events) or (
        is_active_follow_up_coalescing_key(key)
        and any(
            pending.notice is not None
            and pending.notice.followed_response
            and not source_kind_bypasses_coalescing(pending.facts.source_kind)
            for pending in ordered_pending_events
        )
    )
    prompt_rendering = _render_coalesced_prompt(
        ordered_pending_events,
        active_follow_up=active_follow_up,
        timestamp_formatter=timestamp_formatter,
    )
    source_event_ids = tuple(pending_event.event.event_id for pending_event in ordered_pending_events)
    source_event_prompts = _batch_source_event_prompts(ordered_pending_events)
    source_event_metadata = _batch_source_event_metadata(ordered_pending_events)
    routed_aliases = tuple(
        alias for pending_event in ordered_pending_events for alias in pending_event.facts.discovery_event_ids
    )
    facts = _batch_facts(ordered_pending_events)

    def detach_notices() -> None:
        for pending_event in ordered_pending_events:
            pending_event.notice = None

    return PreparedTurn(
        room=primary_pending_event.room,
        event=replace(primary_pending_event.event, body=prompt_rendering.prompt),
        facts=facts,
        # One source's prompt is its own ``dispatch_prompt_for_event``, the command's canonical text.
        command=command_for(facts, prompt_rendering.prompt, len(source_event_ids)),
        thread_model_choice=_batch_thread_model_choice(ordered_pending_events),
        handled_turn=TurnRecord.create(
            source_event_ids,
            discovery_event_ids=routed_aliases,
            source_event_prompts=source_event_prompts,
            source_event_revisions={
                pending.event.event_id: pending.event.source["content"][ROUTE_REVISION_KEY]
                for pending in ordered_pending_events
                if ROUTE_REVISION_KEY in pending.event.source.get("content", {})
            },
            source_dispositions={
                pending.event.event_id: disposition
                for pending in ordered_pending_events
                if (disposition := _source_disposition(pending, source_event_prompts[pending.event.event_id]))
                is not None
            },
            source_event_metadata=(
                source_event_metadata
                if len(source_event_ids) > 1 or routed_aliases or facts.acts_for_requester
                else None
            ),
            requester_id=facts.run_requester_id,
        ),
        coalescing_key=key,
        active_follow_up=active_follow_up,
        stopped_reply=any(stopped),
        unaddressed_stop=any(
            did_stop and address.event.for_another_participant is None and not address.off_room_address
            for did_stop, address in zip(stopped, addresses, strict=True)
        ),
        payload=_batch_payload_metadata(ordered_pending_events, addresses),
        current_prompt_is_structured=prompt_rendering.is_structured,
        media_events=tuple(
            pending_event.event.raw_event
            for pending_event in ordered_pending_events
            if pending_event.event.raw_event is not None
        ),
        claims=tuple(event.claim for event in ordered_pending_events if event.claim is not None),
        notices=tuple(event.notice for event in ordered_pending_events if event.notice is not None),
        selection=next((event.selection for event in ordered_pending_events if event.selection is not None), None),
        queued_follow_up_notices=queued_follow_up_notices,
        queues_other_run=queues_other_run,
        queued_submission_for_another=queued_submission_for_another,
        detach_notices=detach_notices,
        mid_turn_mode=coalesced_mid_turn_mode(
            _submission_mid_turn_mode(group[-1], address) for group, address in zip(groups, addresses, strict=True)
        ),
    )
