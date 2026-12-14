"""Pending-turn and acknowledged-answer proofs for dispatch sequencing."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, cast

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
from mindroom.turn_record import SourceDisposition
from mindroom.turns.facts import command_for, is_authored_prompt, is_voice_echo

if TYPE_CHECKING:
    import structlog

    from mindroom.coalescing.batch import PreparedTurn
    from mindroom.dispatch_handoff import PreparedIngress
    from mindroom.event_journal.models import JournalEvent, VisibleMessage
    from mindroom.event_journal.views import PendingTurnView
    from mindroom.ingress_validation import IngressValidator
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.response_payload_preparation import DispatchPayloadInputs
    from mindroom.turn_policy import PreparedDispatch, ResponseAction
    from mindroom.turn_record import SourceEventRevision, TurnRecord
    from mindroom.turns.facts import IngressFacts, RunIdentity

__all__ = [
    "has_newer_answered_thread_turn",
    "has_newer_unresponded_in_thread",
    "has_newer_unresponded_journal_thread_event",
    "may_be_superseded_by_answered_turn",
    "may_be_superseded_static",
    "newest_source_timestamp",
    "prepare_answer_proof",
]

# Classify a stored item from its sender and Matrix source the way ingress classifies a live event.
type _Classify = Callable[[str, Mapping[str, object]], IngressFacts]
# Which of these events already have a terminal outcome, answered or redacted in the turn's room.
type _HandledLookup = Callable[[Collection[str]], Awaitable[frozenset[str]]]
type _CommandClaimLookup = Callable[[str], Awaitable[bool]]
# Whether a stored message may be for other agents or people only, with the same requester as live ingress.
type _ForAnotherParticipant = Callable[[str, Mapping[str, object], IngressFacts], Awaitable[bool]]


def may_be_superseded_static(turn: PreparedTurn, dispatch: PreparedDispatch, record: TurnRecord) -> bool:
    """Only ordinary requester turns can be skipped in favor of a newer prompt."""
    return (
        dispatch.envelope.origin.may_be_superseded_by_newer_requester_turn
        and record.sources_all_from_requester(dispatch.requester_user_id)
        # A later prompt cannot stand in for a goal change before admission applies it.
        and dispatch.source_disposition not in {SourceDisposition.GOAL, SourceDisposition.GOAL_RESUME}
        # History shows a voice message as a file, not as the transcript the turn would post.
        and not (turn.payload.voice_transcript or turn.payload.raw_audio_fallback)
    )


def may_be_superseded_by_answered_turn(turn: PreparedTurn, dispatch: PreparedDispatch, record: TurnRecord) -> bool:
    """Require one thread and a way to prove the authored time of every source."""
    thread_id = dispatch.target.resolved_thread_id
    if (
        thread_id is None
        or (turn.coalescing_key.thread_id is not None and not turn.all_sources_in_coalescing_thread)
        or (record.is_coalesced and turn.coalescing_key.thread_id != thread_id)
    ):
        return False
    # Hidden routes bypass coalescing: only a lone route naming one original has a revision to check.
    if (record.discovery_event_ids or turn.facts.discovery_event_ids) and (
        record.is_coalesced or not (turn.facts.human_route and len(turn.facts.routed_event_ids) == 1)
    ):
        return False
    return may_be_superseded_static(turn, dispatch, record)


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
    classify: _Classify,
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


async def _routed_prompt_timestamp(
    pending_turns: PendingTurnView,
    *,
    room_id: str,
    thread_id: str,
    event_id: str,
    selected_revision: SourceEventRevision | None,
    run_identity: RunIdentity,
    classify: _Classify,
) -> int | None:
    # A replay's hidden route is not the authored prompt. A changed revision needs locked route refresh.
    original = await _retained_routed_original(
        pending_turns,
        room_id=room_id,
        thread_id=thread_id,
        event_id=event_id,
        selected_revision=selected_revision,
    )
    if original is not None and _is_routed_authored_prompt(original, run_identity, classify):
        return max(original.created_ts, original.revision_ts)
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
    classify: _Classify,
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
) -> tuple[
    tuple[EligiblePrompt, ...],
    Callable[[SourceEventRevision | None], Awaitable[tuple[EligiblePrompt, ...]]] | None,
]:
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
    classify: _Classify,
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
            event_ts = await _routed_prompt_timestamp(
                pending_turns,
                room_id=room_id,
                thread_id=thread_id,
                event_id=routed_event_id,
                selected_revision=routed_revision,
                run_identity=run_identity,
                classify=classify,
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


async def has_newer_unresponded_in_thread(
    event: PreparedIngress,
    run_identity: RunIdentity,
    thread_history: Sequence[ResolvedVisibleMessage],
    *,
    may_be_superseded_by_newer_requester_turn: bool,
    pending_turns: PendingTurnView,
    classify: _Classify,
    is_handled: _HandledLookup,
    for_another_participant: _ForAnotherParticipant,
    has_command_claim: _CommandClaimLookup,
    logger: structlog.stdlib.BoundLogger,
) -> bool:
    """Return True when full thread history proves a newer unhandled turn of the same run identity exists.

    Only a message the journal still owes work can become that turn: one this
    agent already settled without answering, such as a voice note it ignored as
    addressed to another agent, never will.
    """
    if not may_be_superseded_by_newer_requester_turn:
        return False
    event_ts = event.server_timestamp
    if event_ts is None or not thread_history:
        return False
    newer = [
        message
        for message in thread_history
        if message.timestamp is not None and message.timestamp > event_ts and message.event_id != event.event_id
    ]
    pending = await pending_turns.pending_among([message.event_id for message in newer])
    newer = [message for message in newer if message.event_id in pending]
    handled = await is_handled([message.event_id for message in newer]) if newer else frozenset()
    for message in newer:
        if not await _is_unresponded_requester_event(
            message,
            source={"content": message.content},
            body=message.body,
            run_identity=run_identity,
            classify=classify,
            handled=handled,
            for_another_participant=for_another_participant,
            has_command_claim=has_command_claim,
        ):
            continue
        logger.info(
            "Newer unresponded message from same sender in thread may supersede older message",
            older_event_id=event.event_id,
            newer_event_id=message.event_id,
        )
        return True
    return False


async def _is_unresponded_requester_event(
    event: JournalEvent | ResolvedVisibleMessage,
    *,
    source: Mapping[str, object],
    body: object,
    run_identity: RunIdentity,
    classify: _Classify,
    handled: Collection[str],
    for_another_participant: _ForAnotherParticipant,
    has_command_claim: _CommandClaimLookup,
) -> bool:
    """Return whether a normalized candidate is an unanswered turn of the same run identity.

    The filters SQL cannot express. Whose turn an event really is depends on
    trusted relay metadata inside its content, a voice transcript echo is a
    display artifact rather than a turn, a message that may be for another
    participant -- one mentioning only others, or an upload or untranscribed
    voice message whose addressee is not known yet -- may never become this
    agent's turn, and a command exits dispatch long before a response would be
    owed -- so none of the four can be decided from a column.

    ``handled`` stays even though a pending row is the journal's own answer
    to "unfinished". The two records settle at different moments: a source is
    handed to the outbox when its answer becomes durable, and the turn's own
    row records the terminal outcome separately, so a turn recorded there
    before a crash replays as a pending row afterwards. Trusting pending alone
    would let an already-answered message suppress an older one forever.

    A run identity is the requester plus the speaker who wrote for it, as coalescing keeps them apart, so the
    senders of a contact room, who all run as its agent's owner, never supersede one another.
    """
    facts = classify(event.sender, source)
    content = source.get("content")
    if is_voice_echo(facts, content) or facts.run_identity != run_identity:
        return False
    if event.event_id in handled or await for_another_participant(event.event_id, source, facts):
        return False
    if isinstance(body, str):
        command_text = (
            body_without_tool_markers(body, cast("Mapping[str, object]", content))
            if isinstance(content, Mapping)
            else body
        )
        if command_for(facts, command_text) is not None:
            return False
    # Ingress still recovers an already claimed slash command after a plugin removes its spelling.
    return not await has_command_claim(event.event_id)


async def has_newer_unresponded_journal_thread_event(
    *,
    room_id: str,
    event: PreparedIngress,
    run_identity: RunIdentity,
    thread_id: str | None,
    may_be_superseded_by_newer_requester_turn: bool,
    pending_turns: PendingTurnView,
    classify: _Classify,
    is_handled: _HandledLookup,
    for_another_participant: _ForAnotherParticipant,
    has_command_claim: _CommandClaimLookup,
    logger: structlog.stdlib.BoundLogger,
) -> bool:
    """Return positive journal proof of a newer requester turn for degraded replay history.

    The negative-proof sibling of ``has_newer_unresponded_in_thread``, for
    turns whose thread history could not be read. It acts only on proof, so
    every way of not knowing -- an unreadable journal included -- means the
    older turn runs.
    """
    if thread_id is None or event.server_timestamp is None or not may_be_superseded_by_newer_requester_turn:
        return False
    try:
        candidates = await pending_turns.pending_thread_events_after(
            room_id=room_id,
            thread_id=thread_id,
            after_origin_server_ts=int(event.server_timestamp),
            excluding_event_id=event.event_id,
        )
        handled = await is_handled([candidate.event_id for candidate in candidates]) if candidates else frozenset()
    except Exception as exc:
        logger.warning(
            "Failed to read pending thread events for degraded thread replay guard",
            event_id=event.event_id,
            room_id=room_id,
            thread_id=thread_id,
            error=str(exc),
        )
        return False

    for candidate in candidates:
        content = candidate.source.get("content")
        body = cast("Mapping[str, object]", content).get("body") if isinstance(content, Mapping) else None
        try:
            unresponded = await _is_unresponded_requester_event(
                candidate,
                source=candidate.source,
                body=body,
                run_identity=run_identity,
                classify=classify,
                handled=handled,
                for_another_participant=for_another_participant,
                has_command_claim=has_command_claim,
            )
        except Exception:
            # A candidate that cannot be judged, such as one whose transcript cannot be read, proves nothing.
            logger.exception(
                "Failed to judge a pending journal event for degraded thread replay guard",
                event_id=event.event_id,
                candidate_event_id=candidate.event_id,
                thread_id=thread_id,
            )
            continue
        if unresponded:
            logger.info(
                "Newer pending journal event from same sender may supersede older message in degraded thread replay guard",
                older_event_id=event.event_id,
                newer_event_id=candidate.event_id,
                thread_id=thread_id,
            )
            return True
    return False
