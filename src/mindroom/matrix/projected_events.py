"""What one readable Matrix event adds to the visible-message projection.

Live sync, history walks and delivery observation all project through here, so
a conversation reads the same however its events arrived.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import nio

from mindroom.event_journal.projection import ProjectedEvent, thread_root
from mindroom.matrix.event_types import POLL_START_EVENT_TYPES, VISIBLE_MESSAGE_EVENT_TYPES, is_timeline_event
from mindroom.matrix.polls import parse_poll_start_event_content
from mindroom.matrix_content_keys import is_tool_approval_notice
from mindroom.matrix_identifiers import has_agent_username, storable_matrix_id
from mindroom.tool_system.events import tool_markers_in_text

if TYPE_CHECKING:
    from collections.abc import Mapping

__all__ = ["projected_event"]


def _is_redacted(source: Mapping[str, object]) -> bool:
    unsigned = source.get("unsigned")
    return isinstance(unsigned, dict) and "redacted_because" in unsigned


def _redaction_target(event: nio.Event) -> str | None:
    """Return the event one event deletes, if it deletes one.

    A deletion has two shapes and both mean the same thing. The
    ``m.room.redaction`` event itself names its target; room version 11 moved
    ``redacts`` into content while servers still serve the top-level key over
    the client-server API, which is what nio parses.

    The other shape is the deleted event itself, which comes back with its
    content stripped and ``redacted_because`` in ``unsigned``. That one carries
    the whole fact on its own, and for a thread walk it is the only shape there
    is: a redaction carries no ``m.relates_to``, so it is not in any relation
    tree. Reading it as a redaction of itself is what makes both walks agree.

    The second shape is confined to events this projection could be storing. A
    redaction preserves its target's ``type``, so the type check is enough to
    say so, and without it a redacted reaction or state event would record a
    redaction of itself -- a durable row naming an event no visible message
    ever had, which deletes nothing and has to be read past forever after.
    """
    if isinstance(event, nio.RedactionEvent):
        # A redaction is never encrypted, so a decrypted one is a sender's claim the homeserver never checked.
        return None if event.decrypted else storable_matrix_id(event.redacts)
    if event.source.get("type") not in VISIBLE_MESSAGE_EVENT_TYPES:
        return None
    return event.event_id if _is_redacted(event.source) else None


def projected_event(room_id: str, event: nio.Event) -> ProjectedEvent | None:
    """Return the message, edit or deletion one readable event is, or nothing.

    A deletion projects as a deletion wherever it was read. Dropping one a
    history walk met would leave a message deleted inside a skipped gap visible.
    """
    event_type = event.source.get("type")
    if not isinstance(event_type, str) or not is_timeline_event(event.source):
        return None
    content = event.source.get("content")
    content = content if isinstance(content, dict) else {}
    # Like the legacy custom event type, approval cards are not conversation messages.
    if event_type == "m.room.message" and is_tool_approval_notice(content):
        return None
    is_poll = event_type in POLL_START_EVENT_TYPES
    if not is_poll and has_agent_username(event.sender):
        # Matrix holds an agent's reply without its tool markers; the projection holds it with them.
        content = tool_markers_in_text(content)
    redacts = _redaction_target(event)
    if redacts is None:
        if not content or event_type not in VISIBLE_MESSAGE_EVENT_TYPES:
            return None
        if is_poll and not parse_poll_start_event_content(content, event_type):
            return None
    return ProjectedEvent(
        event_id=event.event_id,
        room_id=room_id,
        thread_id=thread_root(content),
        sender=event.sender,
        origin_server_ts=event.server_timestamp,
        content=content,
        redacts_event_id=redacts,
        transaction_id=event.transaction_id,
        event_type=event_type,
    )
