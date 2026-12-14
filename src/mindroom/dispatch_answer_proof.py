"""Assemble and look up evidence of answered prompts for dispatch.

``edit_regenerator`` and ``turn_rerun`` intentionally omit answer certifications so replay stays conservative.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

from mindroom.constants import VOICE_RAW_AUDIO_FALLBACK_KEY, VOICE_TRANSCRIPT_KEY
from mindroom.matrix.event_info import EventInfo, event_type_supports_thread_relations
from mindroom.matrix.thread_membership import (
    ThreadMembershipAccess,
    ThreadResolution,
    ThreadResolutionState,
    resolve_event_thread_membership,
)
from mindroom.matrix_content_keys import ROUTE_VOICE_TRANSCRIPTS_KEY
from mindroom.response_sources import EligiblePrompt
from mindroom.tool_system.events import body_without_tool_markers
from mindroom.turns.facts import is_authored_prompt

if TYPE_CHECKING:
    from collections.abc import Callable

    import structlog

    from mindroom.coalescing.batch import PreparedTurn
    from mindroom.event_journal.models import VisibleMessage
    from mindroom.event_journal.views import PendingTurnView
    from mindroom.ingress_validation import IngressValidator
    from mindroom.response_payload_preparation import DispatchPayloadInputs
    from mindroom.response_sources import CertifyRoutedPrompt
    from mindroom.turn_policy import PreparedDispatch, ResponseAction
    from mindroom.turn_record import SourceEventRevision, TurnRecord
    from mindroom.turns.facts import RunIdentity, SourceClassifier

__all__ = ["has_newer_answered_thread_turn", "newest_source_timestamp", "prepare_answer_proof"]


def newest_source_timestamp(record: TurnRecord, event_timestamp: float | None) -> float | None:
    """The answer must postdate every source and its selected edit, not just the last event received."""
    metadata = record.source_event_metadata or {}
    revisions = record.source_event_revisions or {}
    timestamps = []
    for source_id in record.source_event_ids:
        timestamp = event_timestamp
        if record.is_coalesced:
            source = metadata.get(source_id)
            timestamp = source.timestamp_ms if source is not None else None
        if timestamp is None:
            return None
        revision = revisions.get(source_id)
        timestamps.append(max(timestamp, revision[0]) if revision is not None else timestamp)
    return max(timestamps, default=None)


def _is_routed_authored_prompt(
    original: VisibleMessage,
    run_identity: RunIdentity,
    classify: SourceClassifier,
) -> bool:
    """Classify the retained human message, not the reply-triggering relay."""
    content = original.content
    facts = classify(original.sender, {"content": content, "type": original.event_type})
    return (
        facts.run_identity == run_identity
        and isinstance(body := content.get("body"), str)
        and is_authored_prompt(facts, body_without_tool_markers(body, content))
    )


def _retained_event_info(message: VisibleMessage, related_event_id: str | None) -> EventInfo | None:
    """Recover relation information from the journal without trusting an edit's replacement content."""
    if not event_type_supports_thread_relations(message.event_type):
        return None
    if message.revision_event_id == message.logical_event_id:
        content = message.content
    elif related_event_id is not None or message.thread_id is not None:
        # Recreate only the original relation hop; an edit's m.new_content cannot establish membership.
        content = {"m.relates_to": {"m.in_reply_to": {"event_id": related_event_id}}}
    else:
        return None
    info = EventInfo.from_event({"content": content, "type": message.event_type})
    return replace(info, thread_id=message.thread_id) if message.thread_id is not None else info


async def _has_retained_thread_relation(
    pending_turns: PendingTurnView,
    room_id: str,
    thread_id: str,
    original: EventInfo,
) -> bool:
    """Follow ingress's relation rules using only the active journal projection."""

    async def fetch_event_info(room_id: str, event_id: str) -> EventInfo | None:
        retained = await pending_turns.read_retained_message(room_id=room_id, event_id=event_id)
        return None if retained is None else _retained_event_info(*retained)

    async def lookup_thread_id(_room_id: str, _event_id: str) -> None:
        # One retained-message read supplies both the native thread and the relation.
        return None

    async def prove_thread_root(_room_id: str, root_id: str) -> ThreadResolution:
        # The completed threaded reply already proves this root; a relation walk must still reach it.
        if root_id == thread_id:
            return ThreadResolution(ThreadResolutionState.THREADED, root_id)
        return ThreadResolution(ThreadResolutionState.ROOM_LEVEL)

    resolution = await resolve_event_thread_membership(
        room_id,
        original,
        access=ThreadMembershipAccess(lookup_thread_id, fetch_event_info, prove_thread_root),
    )
    return resolution.thread_id == thread_id


async def _retained_routed_original(
    pending_turns: PendingTurnView,
    *,
    room_id: str,
    thread_id: str,
    event_id: str,
    selected_revision: SourceEventRevision | None,
) -> VisibleMessage | None:
    """Return the selected original only if its revision and thread membership are still provable."""
    retained = await pending_turns.read_retained_message(room_id=room_id, event_id=event_id)
    if retained is None:
        return None
    original = retained[0]
    selected = selected_revision or (original.created_ts, event_id)
    if selected != (original.revision_ts, original.revision_event_id):
        return None
    if thread_id in {original.thread_id, event_id} or (
        (info := _retained_event_info(*retained)) is not None
        and await _has_retained_thread_relation(pending_turns, room_id, thread_id, info)
    ):
        return original
    return None


async def _routed_eligible_prompt(
    selected_revision: SourceEventRevision | None,
    *,
    pending_turns: PendingTurnView,
    room_id: str,
    thread_id: str,
    logical_event_id: str,
    event_id: str,
    original_sender: str | None,
    run_identity: RunIdentity,
    classify: SourceClassifier,
    resolve_alias: Callable[[str], str],
    logger: structlog.stdlib.BoundLogger,
) -> tuple[EligiblePrompt, ...]:
    """Certify the retained human original selected by an authenticated, single-original route."""
    try:
        original = await _retained_routed_original(
            pending_turns,
            room_id=room_id,
            thread_id=thread_id,
            event_id=event_id,
            selected_revision=selected_revision,
        )
        if (
            original is not None
            and original_sender is not None
            and resolve_alias(original.sender) == resolve_alias(original_sender)
        ):
            content = original.content
            if (
                content.get("msgtype") != "m.audio"
                and not (content.get(VOICE_TRANSCRIPT_KEY) or content.get(VOICE_RAW_AUDIO_FALLBACK_KEY))
                and _is_routed_authored_prompt(original, run_identity, classify)
            ):
                return (
                    EligiblePrompt(
                        logical_event_id,
                        event_id,
                        original.revision_event_id,
                        *run_identity,
                        original.created_ts,
                    ),
                )
    except Exception:
        logger.exception("Could not verify a routed prompt for answer projection", event_id=event_id)
    return ()


def prepare_answer_proof(
    turn: PreparedTurn,
    dispatch: PreparedDispatch,
    action: ResponseAction,
    record: TurnRecord,
    payload: DispatchPayloadInputs,
    *,
    pending_turns: PendingTurnView,
    ingress: IngressValidator,
    logger: structlog.stdlib.BoundLogger,
) -> tuple[tuple[EligiblePrompt, ...], CertifyRoutedPrompt | None]:
    """Select authored prompts a model reply may certify, deferring a route's revision check to the response lock."""
    thread_id = dispatch.target.resolved_thread_id
    if thread_id is None or action.kind not in {"individual", "team"} or turn.selection is not None:
        return (), None
    identity = (dispatch.requester_user_id, dispatch.envelope.origin.speaker_id)
    if (
        turn.facts.human_route
        and len(turn.facts.routed_event_ids) == 1
        and not (
            payload.raw_audio_fallback
            or payload.voice_transcript
            or record.is_coalesced
            or turn.event.source.get("content", {}).get(ROUTE_VOICE_TRANSCRIPTS_KEY)
        )
    ):
        return (), partial(
            _routed_eligible_prompt,
            pending_turns=pending_turns,
            room_id=dispatch.target.room_id,
            thread_id=thread_id,
            logical_event_id=turn.event.event_id,
            event_id=turn.facts.routed_event_ids[0],
            original_sender=turn.facts.original_sender,
            run_identity=identity,
            classify=partial(ingress.classify_source, room_id=turn.room.room_id),
            resolve_alias=ingress.resolve_requester_alias,
            logger=logger,
        )
    # Lane promotion can mix thread members with unrelated uploads; certify each source separately.
    revisions = record.source_event_revisions or {}
    prompts = tuple(
        replace(prompt, revision_event_id=revisions.get(prompt.logical_event_id, (0, prompt.logical_event_id))[1])
        for prompt, admitted in turn.eligible_prompts
        if (prompt.requester_id, prompt.speaker) == identity
        and (admitted == thread_id or (admitted is None and prompt.authored_event_id == thread_id))
    )
    return prompts, None


async def has_newer_answered_thread_turn(
    *,
    room_id: str,
    thread_id: str | None,
    event_id: str,
    source_timestamp_ms: float | None,
    run_identity: RunIdentity,
    source_event_ids: tuple[str, ...],
    pending_turns: PendingTurnView,
    classify: SourceClassifier,
    logger: structlog.stdlib.BoundLogger,
    discovery_event_ids: tuple[str, ...] = (),
    routed_event_id: str | None = None,
    routed_revision: SourceEventRevision | None = None,
) -> bool:
    """Find a durably answered requester prompt newer than the sources it would supersede."""
    if thread_id is None:
        return False
    try:
        event_ts = source_timestamp_ms
        if routed_event_id is not None:
            # The hidden route is not the authored prompt. A changed revision needs locked route refresh.
            original = await _retained_routed_original(
                pending_turns,
                room_id=room_id,
                thread_id=thread_id,
                event_id=routed_event_id,
                selected_revision=routed_revision,
            )
            event_ts = (
                max(original.created_ts, original.revision_ts)
                if original is not None and _is_routed_authored_prompt(original, run_identity, classify)
                else None
            )
        if event_ts is None:
            logger.debug("No authored timestamp proof for replay", event_id=event_id)
            return False
        return await pending_turns.has_newer_answered_thread_prompt(
            room_id=room_id,
            thread_id=thread_id,
            requester_id=run_identity[0],
            speaker=run_identity[1],
            after_origin_server_ts=int(event_ts),
            source_event_ids=source_event_ids,
            discovery_event_ids=discovery_event_ids,
        )
    except Exception:
        logger.exception("Failed to verify newer answered thread turns", event_id=event_id, thread_id=thread_id)
    return False
