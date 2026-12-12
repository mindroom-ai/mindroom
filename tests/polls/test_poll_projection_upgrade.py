"""Pre-poll projection rows survive startup on both journal backends."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.test_journal_upgrade_boundary import legacy_database as _legacy_database

if TYPE_CHECKING:
    from tests.test_journal_upgrade_boundary import _LegacyDatabase

legacy_database = _legacy_database


@pytest.mark.asyncio
async def test_upgrade_backfills_projected_event_types(legacy_database: _LegacyDatabase) -> None:
    """Backfill existing rows, allow held edits of distinct types, and reopen idempotently."""
    legacy_database.execute("""
        INSERT INTO visible_messages VALUES (
            '@bot:example.org', '!room:example.org', '$message', '', '@user:example.org', 1,
            '$message', 1, '{"body":"old message"}', NULL, 0);
        INSERT INTO unresolved_edits VALUES (
            '@bot:example.org', '!room:example.org', '$other', '@user:example.org', '$edit', 3, '{"body":"old edit"}');
    """)
    await legacy_database.open().close()
    assert legacy_database.query("SELECT event_type, content_json FROM visible_messages") == [
        ("m.room.message", '{"body":"old message"}'),
    ]
    legacy_database.execute("""
        INSERT INTO unresolved_edits (
            principal_id, room_id, target_event_id, sender, edit_event_id, edit_ts, content_json, event_type
        ) VALUES ('@bot:example.org', '!room:example.org', '$other', '@user:example.org', '$poll', 4, '{}', 'm.poll.start');
    """)
    await legacy_database.open().close()
    assert legacy_database.query("SELECT event_type, content_json FROM unresolved_edits ORDER BY edit_ts") == [
        ("m.room.message", '{"body":"old edit"}'),
        ("m.poll.start", "{}"),
    ]
