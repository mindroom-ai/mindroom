"""Conversation identity shared by job discovery and follow-ups."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["ConversationKey"]


@dataclass(frozen=True)
class ConversationKey:
    """The background work of one requester in one conversation, owned by the entity that answers there.

    That entity is an agent, or a team, which owns the work its members started.
    """

    recipient: str
    room_id: str
    thread_id: str | None
    requester_id: str
    # Work a silent schedule started is reported silently, so visible replies never hear of it, and the reverse.
    silent: bool
