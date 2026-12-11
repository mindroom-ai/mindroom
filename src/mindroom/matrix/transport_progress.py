"""Which self-authored revisions are transport rather than conversation content.

A streamed answer reaches Matrix as one original followed by a run of
``m.replace`` edits, each carrying a little more of the same reply. Those edits
are how the answer travels, not what it says: the conversation gained exactly
one message, whose body is whatever the stream finally settled on. Reducing
every progress echo into the projection rewrites that row once per edit and
arrives where it would have arrived anyway.

The rule is deliberately narrow, and each clause is load-bearing:

- Only replacements are skipped. The initial placeholder is an original and is
  the logical message the terminal body will land on, so dropping it would
  leave the answer with nothing to revise.
- Only this bot's own replacements are skipped. A status is a claim, not a
  permission, so a user-authored edit reduces normally whatever it advertises.
- Only non-terminal statuses are skipped. ``completed`` is the answer, and
  ``cancelled``, ``error``, and ``interrupted`` are the answer being cut short;
  prompt preparation tells those four apart from one another and from a stream
  still running, so all four must reach the projection.

The last clause is also why a crash mid-stream is safe. The logical row stays
at the placeholder, and after the restart the reply's records end the reply
with a terminal write whose echo then reduces like any other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from mindroom.event_journal.projection import replacement_target, visible_content
from mindroom.matrix_content_keys import (
    STREAM_STATUS_KEY,
    STREAM_STATUS_PENDING,
    STREAM_STATUS_STREAMING,
    UNFINISHED_REPLY_STATUSES,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.event_journal.projection import ProjectedEvent

__all__ = ["is_transport_progress_revision", "is_transport_progress_source", "is_unfinished_reply"]

# The only two statuses that promise another revision is coming. Everything
# else is the last thing this message will ever say, including the three ways a
# stream ends badly.
_TRANSPORT_STREAM_STATUSES = frozenset({STREAM_STATUS_PENDING, STREAM_STATUS_STREAMING})


def is_transport_progress_revision(event: ProjectedEvent, *, self_sender: str) -> bool:
    """Return whether one event is this bot's own still-running streaming edit."""
    if event.sender != self_sender:
        return False
    if replacement_target(event.content) is None:
        return False
    return visible_content(event.content).get(STREAM_STATUS_KEY) in _TRANSPORT_STREAM_STATUSES


def is_unfinished_reply(content: Mapping[str, object]) -> bool:
    """Return whether one shown revision says its reply will be revised again.

    Wider than transport: a reply waiting for a tool approval is unfinished,
    but its pause is content the conversation keeps. Anyone can write a
    status, so a value that is not text is not one.
    """
    status = content.get(STREAM_STATUS_KEY)
    return isinstance(status, str) and status in UNFINISHED_REPLY_STATUSES


def is_transport_progress_source(source: Mapping[str, object], *, self_sender: str) -> bool:
    """Drop only clearly self-authored plaintext nonterminal replacements."""
    if source.get("type") != "m.room.message" or source.get("sender") != self_sender:
        return False
    content = source.get("content")
    if not isinstance(content, dict):
        return False
    message_content = cast("Mapping[str, object]", content)
    return (
        replacement_target(message_content) is not None
        and visible_content(message_content).get(STREAM_STATUS_KEY) in _TRANSPORT_STREAM_STATUSES
    )
