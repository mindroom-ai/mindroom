"""Pre-poll projection rows survive startup on both journal backends."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mindroom.matrix.conversation_reads import ConversationReader, projected_visible_messages
from mindroom.matrix.polls import PollStart, build_poll_start_content, format_poll_context_summary
from tests.polls.conftest import wire_event
from tests.test_conversation_hydration import ROOM, FakeClient, hydrator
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


@pytest.mark.asyncio
async def test_pre_poll_walk_markers_backfill_room_and_thread(
    legacy_database: _LegacyDatabase,
    draft: PollStart,
) -> None:
    """A complete pre-poll walk cannot certify history; the next strict read projects the old polls."""
    await legacy_database.open().close()
    legacy_database.execute("""
        INSERT INTO conversation_hydration (
            principal_id, room_id, thread_id, membership_epoch, complete, attempted_policy_rank, walk_version
        ) VALUES
            ('@bot:example.org', '!room:example.org', '', 0, 1, 0, 1),
            ('@bot:example.org', '!room:example.org', '$thread', 0, 1, 0, 2);
    """)
    content = build_poll_start_content(draft)
    client = FakeClient(
        history=[wire_event("$room-poll", content)],
        events={"$thread": wire_event("$thread", content)},
    )
    store = legacy_database.open()
    try:
        principal = store.principal("@bot:example.org")
        reader = ConversationReader(store=principal, hydrator=hydrator(principal, client))
        for thread_id, event_id in ((None, "$room-poll"), ("$thread", "$thread")):
            page = await reader.read_strict(room_id=ROOM, thread_id=thread_id, limit=10)
            [message] = projected_visible_messages(page)
            assert message.event_id == event_id
            assert message.body == format_poll_context_summary(draft, event_id)
            assert await principal.conversation_is_complete(room_id=ROOM, thread_id=thread_id)
    finally:
        await store.close()
