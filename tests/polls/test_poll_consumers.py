"""Poll starts in the visible timeline never produce autonomous room-message work."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock

import nio
import pytest

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.event_journal.models import ConversationCursor, RoomPage
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix.polls import build_poll_start_content
from mindroom.reactive_triggers.models import RoomCursor
from mindroom.reactive_triggers.service import ReactiveTriggerService
from mindroom.reactive_triggers.store import ReactiveTriggerStore
from tests.polls.conftest import wire_event
from tests.test_listening import ALICE, ROOM, T0, _listening, _ms
from tests.test_reactive_triggers_service import (
    _OTHER,
    _OWNER,
    _ROOM_A,
    _FakeConversationReader,
    _make_config,
    _make_fake_bot,
    _room_message_rule,
    _room_state_snapshot,
    _visible_message,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.event_journal.store import EventJournalStore
    from mindroom.matrix.polls import PollStart

pytestmark = pytest.mark.asyncio


async def test_listening_skips_poll_and_advances_marker(
    tmp_path: Path,
    journal_store: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
    draft: PollStart,
) -> None:
    """A human's poll-only page produces no listening turn; later text is heard normally."""
    listening = _listening(tmp_path, journal_store, monkeypatch)
    await listening.service._poll_once(T0)
    content = build_poll_start_content(draft)
    source = wire_event("$poll", {**content, "m.poll": {}}, sender=ALICE, ts=_ms(10))
    views = ingestion_timeline_views(
        room_id=ROOM,
        source=source,
        self_sender=listening.bot.matrix_id.full_id,
        provenance=nio.TimelineEventProvenance.LIVE,
    )
    assert views is not None
    await listening.journal.admit(*views)
    await listening.service._poll_once(T0 + 100)
    assert listening.turns.contexts == []
    assert listening.marker_event() == "$poll"

    # A room message carrying a poll-shaped extension remains ordinary text.
    later = wire_event(
        "$later",
        {**content, "msgtype": "m.text", "body": "Later text"},
        event_type="m.room.message",
        sender=ALICE,
        ts=_ms(110),
    )
    views = ingestion_timeline_views(
        room_id=ROOM,
        source=later,
        self_sender=listening.bot.matrix_id.full_id,
        provenance=nio.TimelineEventProvenance.LIVE,
    )
    assert views is not None
    await listening.journal.admit(*views)
    await listening.service._poll_once(T0 + 200)
    assert listening.turns.heard_in(ROOM) == [["$later"]]


async def test_room_message_rule_skips_matching_poll_and_advances_cursor(
    tmp_path: Path,
    draft: PollStart,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A matching poll on a page by itself queues no firing, but moves the durable cursor."""
    config, runtime_paths = _make_config(tmp_path)
    store = ReactiveTriggerStore(runtime_paths)
    content = build_poll_start_content(draft)
    poll = replace(_visible_message("$poll"), content={**content, "m.poll": {}}, event_type=draft.event_type)
    page = RoomPage(
        messages=(poll,),
        refresh_pending=(),
        more=False,
        stopped_at=None,
        last_cursor=ConversationCursor(created_ts=poll.created_ts, logical_event_id=poll.logical_event_id),
    )
    reader = _FakeConversationReader(pages=[page])
    bot = _make_fake_bot(reader=reader)
    service = ReactiveTriggerService(
        runtime_paths=runtime_paths,
        config_provider=lambda: config,
        bots=lambda: {"research": bot},
        memberships=AgentReplyMembershipIndex(),
        store=store,
    )
    rule = _room_message_rule(pattern=r"Lunch\?")
    store.create_trigger(rule, initial_cursor=RoomCursor(created_ts=0, logical_event_id=""))
    snapshot = _room_state_snapshot(_ROOM_A, [_OWNER, _OTHER])
    monkeypatch.setattr("mindroom.reactive_triggers.service.read_room_state", AsyncMock(return_value=snapshot))
    await service._poll_room_messages_once()
    assert not store.list_due_firings()
    assert store.get_room_cursor(rule.trigger_id) == RoomCursor(created_ts=poll.created_ts, logical_event_id="$poll")

    text = _visible_message("$text", created_ts=poll.created_ts + 1, content_extra={**content, "body": "Lunch?"})
    reader.pages.append(replace(page, messages=(text,), last_cursor=ConversationCursor(text.created_ts, "$text")))
    await service._poll_room_messages_once()
    [firing] = store.list_due_firings()
    assert firing.event.event_id == "$text"
