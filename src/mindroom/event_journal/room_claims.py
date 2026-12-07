"""Per-event room claims: one saved owner per room event and purpose, shared by every bot of the install."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .turn_rows import fetch_in

if TYPE_CHECKING:
    from .backend import Transaction

__all__ = ["COMMAND_CLAIM_PURPOSE", "claim", "command_events_among", "saved_owner"]

COMMAND_CLAIM_PURPOSE = "command"

_RETENTION_NS = 7 * 24 * 60 * 60 * 10**9


def claim(transaction: Transaction, room_id: str, event_id: str, purpose: str, owner: str, *, now_ns: int) -> str:
    """Save ``owner`` for one room event's purpose unless one is saved, and return the saved owner.

    Expire old transient claims, but keep command claims as durable thread routing facts.
    """
    transaction.execute(
        "DELETE FROM room_event_claims WHERE created_at_ns < ? AND purpose != ?",
        (now_ns - _RETENTION_NS, COMMAND_CLAIM_PURPOSE),
    )
    transaction.execute(
        """
        INSERT INTO room_event_claims (room_id, event_id, purpose, owner, created_at_ns)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT (room_id, event_id, purpose) DO NOTHING
        """,
        (room_id, event_id, purpose, owner, now_ns),
    )
    saved = saved_owner(transaction, room_id, event_id, purpose)
    assert saved is not None
    return saved


def saved_owner(transaction: Transaction, room_id: str, event_id: str, purpose: str) -> str | None:
    """Return the owner saved for one room event's purpose."""
    row = transaction.fetchone(
        "SELECT owner FROM room_event_claims WHERE room_id = ? AND event_id = ? AND purpose = ?",
        (room_id, event_id, purpose),
    )
    return None if row is None else str(row["owner"])


def command_events_among(transaction: Transaction, room_id: str, event_ids: tuple[str, ...]) -> frozenset[str]:
    """Return the given events that have a saved command owner in this room."""
    rows = fetch_in(
        transaction,
        "SELECT event_id FROM room_event_claims WHERE room_id = ? AND purpose = ? AND event_id IN ({in})",
        (room_id, COMMAND_CLAIM_PURPOSE),
        event_ids,
    )
    return frozenset(str(row["event_id"]) for row in rows)
