"""Pure classification rules for live message coalescing."""

from __future__ import annotations

import enum
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

from mindroom.commands.parsing import command_input, parse_goal_text
from mindroom.constants import SUBMISSION_CONTENT_KEY
from mindroom.dispatch_source import (
    IMAGE_SOURCE_KIND,
    MEDIA_SOURCE_KIND,
    VOICE_SOURCE_KIND,
    source_kind_bypasses_coalescing,
)
from mindroom.timestamp_formatting import normalize_timestamp_ms

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from mindroom.turns.facts import RunIdentity

    from .batch import PendingEvent

__all__ = [
    "QueueKind",
    "SubmissionMarker",
    "pending_event_allows_room_scope_batching",
    "pending_event_is_text",
    "pending_events_sent_together",
    "queue_kind",
    "submission_address",
    "submission_groups",
    "submission_marker",
    "submission_marker_from_source",
    "submission_part_addressing",
]


class QueueKind(enum.Enum):
    """Dispatch behavior for one queued event."""

    NORMAL = "normal"
    BYPASS = "bypass"


class SubmissionMarker(NamedTuple):
    """One event's place in the composer submission that sent it."""

    submission_id: str
    # Whether the client sends another event of this submission without the person doing anything.
    more: bool


_ROOM_SCOPE_BATCHING_SOURCE_KINDS: frozenset[str] = frozenset(
    {VOICE_SOURCE_KIND, IMAGE_SOURCE_KIND, MEDIA_SOURCE_KIND},
)


def pending_event_is_text(pending_event: PendingEvent) -> bool:
    """Return whether one pending event is a complete text-like utterance.

    Text (typed messages, voice transcripts, edits) terminates an utterance burst:
    clients upload attachments first and send the caption text last, so a batch
    ending in text is complete and a batch ending in media may still grow.
    """
    return pending_event.event.raw_event is None


def submission_marker_from_source(source: Mapping[str, Any]) -> SubmissionMarker | None:
    """Return the composer submission marker one Matrix event source carries, or None if unmarked or malformed.

    A marker is a mapping with a non-empty string ``id`` and an optional bool
    ``more``, read as False when missing; anything else is no marker.
    """
    content = source.get("content") if isinstance(source, Mapping) else None
    marker = content.get(SUBMISSION_CONTENT_KEY) if isinstance(content, Mapping) else None
    if not isinstance(marker, Mapping):
        return None
    submission_id = marker.get("id")
    more = marker.get("more", False)
    if not isinstance(submission_id, str) or not submission_id or type(more) is not bool:
        return None
    return SubmissionMarker(submission_id, more)


def submission_marker(pending_event: PendingEvent) -> SubmissionMarker | None:
    """Return the composer submission marker one event carries, or None for an unmarked or malformed one."""
    return submission_marker_from_source(pending_event.event.source)


def _submission_key(pending: PendingEvent, marker: SubmissionMarker) -> tuple[str, RunIdentity, str]:
    return pending.event.sender, pending.facts.run_identity, marker.submission_id


def submission_groups[T](
    events: Iterable[T],
    *,
    pending_event: Callable[[T], PendingEvent],
) -> list[list[T]]:
    """Group one eligible queue window in opener order, through each sender's first matching close."""
    groups: list[list[T]] = []
    open_groups: dict[tuple[str, RunIdentity, str], list[T]] = {}
    for item in events:
        pending = pending_event(item)
        marker = submission_marker(pending)
        if marker is None:
            groups.append([item])
            continue
        key = _submission_key(pending, marker)
        group = open_groups.pop(key, None)
        if group is None:
            group = []
            groups.append(group)
        group.append(item)
        if marker.more:
            open_groups[key] = group
    return groups


def submission_part_addressing(pending: PendingEvent) -> bool | None:
    """Marked parts keep an explicit off-room address even when it is not an ordinary room mention."""
    if (addressing := pending.event.for_another_participant) is not None:
        return addressing
    if pending.mention_analysis is not None and pending.mention_analysis.raw_mentioned_agents:
        return True
    return None


def submission_address(parts: Sequence[PendingEvent]) -> PendingEvent:
    """Use the latest addressed part, or the last part when none mentions anyone."""
    return next((part for part in reversed(parts) if submission_part_addressing(part) is not None), parts[-1])


def pending_events_sent_together(earlier: PendingEvent, later: PendingEvent, *, window_seconds: float) -> bool:
    """Return whether two events were sent within one burst window of each other, or by one composer submission.

    Local receipt time collapses when sync catch-up or slow voice readiness
    delivers a backlog at once, so a send burst compares the homeserver's
    origin timestamps. An event without one is never proven to share a burst.
    """
    opened, following = submission_marker(earlier), submission_marker(later)
    if (
        opened is not None
        and opened.more
        and following is not None
        and (_submission_key(earlier, opened) == _submission_key(later, following))
    ):
        return True
    earlier_ms = normalize_timestamp_ms(earlier.event.server_timestamp)
    later_ms = normalize_timestamp_ms(later.event.server_timestamp)
    return (
        earlier_ms is not None and later_ms is not None and abs(later_ms - earlier_ms) <= round(window_seconds * 1000)
    )


def pending_event_allows_room_scope_batching(pending: PendingEvent) -> bool:
    """Return whether a resolved event can batch at room scope."""
    return pending.facts.source_kind in _ROOM_SCOPE_BATCHING_SOURCE_KINDS or pending.event.raw_event is not None


def queue_kind(pending_event: PendingEvent) -> QueueKind:
    """Return the dispatch behavior for one resolved pending event."""
    # A route is a whole turn its steward selected, whatever its kind: it shares a turn with nothing.
    if source_kind_bypasses_coalescing(pending_event.facts.source_kind) or pending_event.facts.routed_event_ids:
        return QueueKind.BYPASS
    body, names = pending_event.event.body, pending_event.facts.mention_names
    if parse_goal_text(command_input(body, names)) is not None:
        return QueueKind.BYPASS
    return QueueKind.NORMAL
