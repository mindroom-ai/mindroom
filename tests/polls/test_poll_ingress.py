"""Poll activity never wakes agents or admits responses/end events."""

from __future__ import annotations

from typing import TYPE_CHECKING

import nio
import pytest

from mindroom.event_journal.models import EventClass, EventKind
from mindroom.matrix.event_info import EventInfo
from mindroom.matrix.event_types import POLL_EVENT_TYPES, POLL_START_EVENT_TYPES, STABLE_POLL_START_TYPE
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix.polls import PollStart, build_poll_start_content
from tests.polls.conftest import wire_event

if TYPE_CHECKING:
    from typing import Any


@pytest.mark.parametrize("provenance", list(nio.TimelineEventProvenance))
@pytest.mark.parametrize("decrypted", [False, True], ids=["plain", "decrypted"])
@pytest.mark.parametrize("event_type", POLL_EVENT_TYPES)
def test_only_start_events_admit_context(
    draft: PollStart,
    stable_content: dict[str, Any],
    provenance: nio.TimelineEventProvenance,
    decrypted: bool,
    event_type: str,
) -> None:
    """A poll, even if addressed to this agent, is never a turn trigger."""
    bot = "@mindroom_general:example.org"
    content = stable_content if event_type == STABLE_POLL_START_TYPE else build_poll_start_content(draft)
    content["m.mentions"] = {"user_ids": [bot]}
    content["m.relates_to"] = {"rel_type": "m.thread", "event_id": "$parent"}
    raw = wire_event("$poll", content, event_type=event_type)
    source_metadata = {"decrypted": True, "verified": True, "sender_key": "key", "session_id": "session"}
    result = ingestion_timeline_views(
        room_id="!room:example.org",
        source=raw,
        self_sender=bot,
        provenance=provenance,
        security_metadata=source_metadata if decrypted else None,
    )
    if event_type not in POLL_START_EVENT_TYPES:
        assert result is None
        return
    assert result is not None
    admitted, projected = result
    assert admitted.kind is EventKind.MESSAGE
    assert admitted.event_class is EventClass.CONTEXT_ONLY
    assert admitted.thread_id == EventInfo.from_event(raw).thread_id == "$parent"
    assert projected is not None
    assert projected.content == content
