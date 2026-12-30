"""Change a source's response duty without changing who owns its replay or callback."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .models import ResponseRole

if TYPE_CHECKING:
    from collections.abc import Collection

    from .backend import Transaction

__all__ = ["discharge", "select"]


def select(
    transaction: Transaction,
    principal_id: str,
    event_ids: tuple[str, ...],
    deleted: Collection[str],
    role: ResponseRole,
) -> None:
    """Keep the addressed route's separate duty and never reopen a discharged source."""
    for event_id in event_ids:
        if event_id not in deleted:
            transaction.execute(
                """
                UPDATE journal_events SET response_role = ?
                WHERE principal_id = ? AND event_id = ? AND state = 'pending' AND work_key IS NOT NULL
                  AND COALESCE(response_role, '') NOT IN (?, ?, ?)
                """,
                (role, principal_id, event_id, ResponseRole.ROUTED, ResponseRole.COVERED, ResponseRole.DISCHARGED),
            )


def discharge(
    transaction: Transaction,
    principal_id: str,
    event_ids: tuple[str, ...],
    deleted: Collection[str],
) -> None:
    """Record an accepted handoff, leaving independent and routed answers no shared receipt."""
    for event_id in event_ids:
        if event_id not in deleted:
            transaction.execute(
                """
                UPDATE journal_events
                SET response_role = CASE WHEN response_role = ? THEN ? ELSE ? END
                WHERE principal_id = ? AND event_id = ? AND state = 'pending' AND work_key IS NOT NULL
                  AND COALESCE(response_role, '') NOT IN (?, ?)
                """,
                (
                    ResponseRole.SELECTED_SHARED,
                    ResponseRole.COVERED,
                    ResponseRole.DISCHARGED,
                    principal_id,
                    event_id,
                    ResponseRole.COVERED,
                    ResponseRole.DISCHARGED,
                ),
            )
