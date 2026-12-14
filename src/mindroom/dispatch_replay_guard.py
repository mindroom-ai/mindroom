"""Supersession eligibility and pending-turn proofs for dispatch sequencing."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

from mindroom.tool_system.events import body_without_tool_markers
from mindroom.turn_record import SourceDisposition
from mindroom.turns.facts import command_for, is_voice_echo

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Sequence

    import structlog

    from mindroom.coalescing.batch import PreparedTurn
    from mindroom.dispatch_handoff import PreparedIngress
    from mindroom.event_journal.models import JournalEvent
    from mindroom.event_journal.views import PendingTurnView
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.turn_policy import PreparedDispatch
    from mindroom.turn_record import TurnRecord
    from mindroom.turns.facts import IngressFacts, RunIdentity, SourceClassifier

__all__ = [
    "has_newer_unresponded_in_thread",
    "has_newer_unresponded_journal_thread_event",
    "may_be_superseded_by_answered_turn",
    "may_be_superseded_static",
]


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


async def has_newer_unresponded_in_thread(
    event: PreparedIngress,
    run_identity: RunIdentity,
    thread_history: Sequence[ResolvedVisibleMessage],
    *,
    may_be_superseded_by_newer_requester_turn: bool,
    pending_turns: PendingTurnView,
    classify: SourceClassifier,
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
    classify: SourceClassifier,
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
    classify: SourceClassifier,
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
