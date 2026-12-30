"""Normalize approval outcomes written before expiry had its own status."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import sqlite3

__all__ = ["migrate_expired_approvals"]


def migrate_expired_approvals(db: sqlite3.Connection) -> None:
    """Backfill expired approvals in the caller's startup transaction."""
    # LEGACY_COMPAT: Expired approvals stored as denials.
    # Legacy format: An approval with status denied and the recorder's exact JSON for raw_status=expired.
    # Last legacy release: v2026.12.405 at this base; the replacement records expired as a separate status.
    # Handling: Update status and summary in place on startup; timestamps, attribution and metadata do not change.
    # Coverage: tests/agent_activity/test_api_query.py::test_status_filter_pages_current_and_legacy_expired_approvals.
    db.execute(
        """
        UPDATE agent_actions SET status = 'expired', summary = 'Tool approval expired'
        WHERE source_kind = 'approval' AND status = 'denied' AND metadata_json = ?
        """,
        ('{"raw_status": "expired"}',),
    )
