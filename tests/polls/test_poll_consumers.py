"""Poll starts in the visible timeline never produce autonomous room-message work."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock

import pytest

from mindroom.agent_reply_membership import AgentReplyMembershipIndex
from mindroom.matrix.conversation_reads import ConversationReader, consecutive_agent_messages
from mindroom.matrix.polls import build_poll_start_content
from mindroom.reactive_triggers.models import RoomCursor
from mindroom.reactive_triggers.service import ReactiveTriggerService
from mindroom.reactive_triggers.store import ReactiveTriggerStore
from tests.polls.conftest import admit_live, wire_event
from tests.test_listening import ALICE, ROOM, T0, _listening, _ms
from tests.test_reactive_triggers_service import (
    _OTHER,
    _OWNER,
    _ROOM_A,
    _FakeHydrator,
    _make_config,
    _make_fake_bot,
    _room_message_rule,
    _room_state_snapshot,
)

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.event_journal.store import EventJournalStore
    from mindroom.matrix.conversation_hydration import ConversationHydrator
    from mindroom.matrix.polls import PollStart

pytestmark = pytest.mark.asyncio


async def test_poll_starts_do_not_change_consecutive_agent_messages(
    tmp_path: Path,
    journal_store: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
    draft: PollStart,
) -> None:
    """Neither sender's polls count, break the streak, or take a slot in the lookback."""
    listening = _listening(tmp_path, journal_store, monkeypatch)
    bot_id = listening.bot.matrix_id.full_id
    await listening.say("$human", 1)
    await listening.say("$agent1", 2, sender=bot_id)
    await listening.say("$agent2", 3, sender=bot_id)
    content = build_poll_start_content(draft)
    for event_id, sender, seconds in [("$agent-poll", bot_id, 4), ("$human-poll", ALICE, 5)]:
        await admit_live(
            listening.journal,
            wire_event(event_id, content, sender=sender, ts=_ms(seconds)),
            room_id=ROOM,
            self_sender=bot_id,
        )
        assert (
            await consecutive_agent_messages(
                listening.bot.conversation_reader,
                listening.config,
                listening.runtime_paths,
                room_id=ROOM,
                thread_id=None,
                limit=3,
            )
            == 2
        )


async def test_listening_polls_do_not_fill_pages_or_delay_the_quiet_turn(
    tmp_path: Path,
    journal_store: EventJournalStore,
    monkeypatch: pytest.MonkeyPatch,
    draft: PollStart,
) -> None:
    """With one slot, a poll before the text cannot take it and a poll after cannot set more."""
    listening = _listening(tmp_path, journal_store, monkeypatch, {"max_messages": 1, "quiet_seconds": 10})
    await listening.service._poll_once(T0)
    content = build_poll_start_content(draft)
    await admit_live(
        listening.journal,
        wire_event("$poll-before", content, sender=ALICE, ts=_ms(2)),
        # A room message carrying a poll-shaped extension remains ordinary text.
        wire_event(
            "$text",
            {**content, "msgtype": "m.text", "body": "Hello"},
            event_type="m.room.message",
            sender=ALICE,
            ts=_ms(3),
        ),
        wire_event("$poll-after", content, sender=ALICE, ts=_ms(4)),
        room_id=ROOM,
        self_sender=listening.bot.matrix_id.full_id,
    )
    await listening.service._poll_once(T0 + 14)
    assert listening.turns.heard_in(ROOM) == [["$text"]]
    assert listening.marker_event() == "$text"


async def test_room_message_rule_does_not_spend_page_slots_on_polls(
    tmp_path: Path,
    journal_store: EventJournalStore,
    draft: PollStart,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A matching poll in the journal cannot delay the text that should fire the rule."""
    config, runtime_paths = _make_config(tmp_path)
    store = ReactiveTriggerStore(runtime_paths)
    journal = journal_store.principal("agent@research")
    bot = _make_fake_bot()
    bot.conversation_reader = ConversationReader(store=journal, hydrator=cast("ConversationHydrator", _FakeHydrator()))
    content = build_poll_start_content(draft)
    await admit_live(
        journal,
        wire_event("$poll", content, sender=_OTHER, ts=1),
        wire_event(
            "$text",
            {**content, "msgtype": "m.text", "body": "Lunch?"},
            event_type="m.room.message",
            sender=_OTHER,
            ts=2,
        ),
        room_id=_ROOM_A,
        self_sender=bot.matrix_id.full_id,
    )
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
    monkeypatch.setattr("mindroom.reactive_triggers.service._MAX_MESSAGES_PER_POLL", 1)
    await service._poll_room_messages_once()
    [firing] = store.list_due_firings()
    assert firing.event.event_id == "$text"
    assert store.get_room_cursor(rule.trigger_id) == RoomCursor(created_ts=2, logical_event_id="$text")
