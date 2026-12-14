"""Replay-guard checks for dispatch sequencing.

Each check logs the newer requester turn it finds as a candidate, because its
caller decides whether that turn supersedes the older one; the live Matrix fuzz
harness reads these lines as evidence that survives a restart cutting that
decision short.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from typing import TYPE_CHECKING, cast

from mindroom.tool_system.events import body_without_tool_markers
from mindroom.turn_record import PreparedVoiceSource, SourceDisposition
from mindroom.turns.facts import command_for, is_voice_echo, source_disposition_for

if TYPE_CHECKING:
    import structlog

    from mindroom.coalescing.batch import PreparedTurn
    from mindroom.dispatch_handoff import PreparedIngress
    from mindroom.event_journal.matrix_delivery_rows import AnsweredThreadTurnSource
    from mindroom.event_journal.models import JournalEvent
    from mindroom.event_journal.views import PendingTurnView
    from mindroom.matrix.client_visible_messages import ResolvedVisibleMessage
    from mindroom.turn_policy import PreparedDispatch
    from mindroom.turn_record import SourceEventRevision, TurnRecord
    from mindroom.turns.facts import IngressFacts, RunIdentity

__all__ = [
    "has_newer_answered_thread_turn",
    "has_newer_unresponded_in_thread",
    "has_newer_unresponded_journal_thread_event",
    "may_be_superseded_by_answered_turn",
    "may_be_superseded_static",
    "newest_source_timestamp",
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
    if thread_id is None or (
        record.is_coalesced
        and (not turn.all_sources_in_coalescing_thread or turn.coalescing_key.thread_id != thread_id)
    ):
        return False
    # Hidden routes bypass coalescing: only a lone route naming one original has a revision to check.
    if (record.discovery_event_ids or turn.facts.discovery_event_ids) and (
        record.is_coalesced or not (turn.facts.human_route and len(turn.facts.routed_event_ids) == 1)
    ):
        return False
    return may_be_superseded_static(turn, dispatch, record)


def newest_source_timestamp(record: TurnRecord, event_timestamp: float | None) -> float | None:
    """The answer must postdate every coalesced source, not just the last one received."""
    if not record.is_coalesced:
        return event_timestamp
    metadata = record.source_event_metadata or {}
    timestamps = []
    for source_id in record.source_event_ids:
        source = metadata.get(source_id)
        if source is None or source.timestamp_ms is None:
            return None
        timestamps.append(source.timestamp_ms)
    return max(timestamps)


def _is_requester_prompt(
    facts: IngressFacts,
    content: Mapping[str, object],
    run_identity: RunIdentity,
    *,
    prepared_voice_json: str | None = None,
) -> bool:
    """Read the human-authored prompt, not a relay's own visible message."""
    if (
        not isinstance(body := content.get("body"), str)
        or facts.run_identity != run_identity
        or not facts.origin.may_be_superseded_by_newer_requester_turn
        or not facts.physical_sender_is_human
        or facts.automation_origin is not None
        or facts.contact_refused
    ):
        return False

    if prepared_voice_json is not None:
        voice = PreparedVoiceSource._from_raw(json.loads(prepared_voice_json))
        if voice is None:
            return False
        body, content = voice.body, voice.to_content()
    text = body_without_tool_markers(body, content)
    return command_for(facts, text) is None and source_disposition_for(facts, text) is None


def _is_answered_requester_prompt(
    candidate: AnsweredThreadTurnSource,
    run_identity: RunIdentity,
    classify: _Classify,
) -> bool:
    if (
        candidate.visible_content_json is None
        or candidate.visible_sender is None
        or candidate.visible_event_type is None
    ):
        return False
    content = json.loads(candidate.visible_content_json)
    return isinstance(content, dict) and _is_requester_prompt(
        classify(candidate.visible_sender, {"content": content, "type": candidate.visible_event_type}),
        content,
        run_identity,
        prepared_voice_json=candidate.prepared_voice_json,
    )


async def _routed_prompt_timestamp(
    pending_turns: PendingTurnView,
    *,
    room_id: str,
    event_id: str,
    selected_revision: SourceEventRevision | None,
    run_identity: RunIdentity,
    classify: _Classify,
) -> int | None:
    # A replay's hidden route is not the authored prompt. If its revision no longer matches,
    # leave the turn to the locked route refresh, which may discover an authored goal change.
    original = await pending_turns.read_retained_message(room_id=room_id, event_id=event_id)
    if original is None:
        return None
    selected = selected_revision or (original.created_ts, event_id)
    if selected != (original.revision_ts, original.revision_event_id):
        return None
    facts = classify(original.sender, {"content": original.content, "type": original.event_type})
    return original.created_ts if _is_requester_prompt(facts, original.content, run_identity) else None


async def has_newer_answered_thread_turn(
    *,
    agent_name: str,
    room_id: str,
    thread_id: str | None,
    event_id: str,
    source_timestamp_ms: float | None,
    run_identity: RunIdentity,
    exclude_event_ids: tuple[str, ...],
    pending_turns: PendingTurnView | None,
    classify: _Classify,
    has_command_claim: _CommandClaimLookup,
    logger: structlog.stdlib.BoundLogger,
    routed_event_id: str | None = None,
    routed_revision: SourceEventRevision | None = None,
) -> bool:
    """Find a durably answered requester prompt newer than the sources it would supersede."""
    if thread_id is None or pending_turns is None:
        return False
    excluded = tuple(dict.fromkeys((event_id, *exclude_event_ids)))
    try:
        event_ts = source_timestamp_ms
        if routed_event_id is not None:
            event_ts = await _routed_prompt_timestamp(
                pending_turns,
                room_id=room_id,
                event_id=routed_event_id,
                selected_revision=routed_revision,
                run_identity=run_identity,
                classify=classify,
            )
        if event_ts is None:
            logger.debug("No authored timestamp proof for replay", event_id=event_id)
            return False
        candidates = await pending_turns.answered_thread_turn_sources_after(
            agent_name=agent_name,
            room_id=room_id,
            thread_id=thread_id,
            requester_id=run_identity[0],
            speaker=run_identity[1],
            after_origin_server_ts=int(event_ts),
            exclude_event_ids=excluded,
        )
        for candidate in candidates:
            if candidate.discovery_event_id in excluded:
                continue
            try:
                if not _is_answered_requester_prompt(candidate, run_identity, classify):
                    logger.debug("No requester prompt proof for answered turn", candidate_event_id=candidate.event_id)
                    continue
            except (TypeError, ValueError):
                logger.debug("Unreadable answered turn payload", candidate_event_id=candidate.event_id)
                continue
            if await has_command_claim(candidate.event_id) or (
                candidate.discovery_event_id is not None and await has_command_claim(candidate.discovery_event_id)
            ):
                continue
            logger.info(
                "Newer answered thread turn may supersede older message",
                older_event_id=event_id,
                newer_event_id=candidate.event_id,
                thread_id=thread_id,
            )
            return True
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
