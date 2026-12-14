"""Common MSC3381 wire fixtures."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import nio
import pytest

from mindroom.matrix.event_types import (
    STABLE_POLL_RESPONSE_TYPE,
    UNSTABLE_POLL_RESPONSE_TYPE,
    UNSTABLE_POLL_START_TYPE,
)
from mindroom.matrix.journal_ingress import ingestion_timeline_views
from mindroom.matrix.polls import PollAnswer, PollStart

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.event_journal.store import PrincipalStore


@pytest.fixture
def draft() -> PollStart:
    """A reusable authoring draft."""
    return PollStart("Lunch?", (PollAnswer("a", "Pizza"), PollAnswer("b", "Tacos"), PollAnswer("c", "Soup")))


@pytest.fixture
def stable_content() -> dict[str, Any]:
    """Literal MSC3381 standard-name start, independent of our payload builders."""
    return {
        "m.text": [{"body": "Lunch?\n1. Pizza\n2. Tacos\n3. Soup"}],
        "m.poll": {
            "kind": "m.disclosed",
            "max_selections": 1,
            "question": {"m.text": [{"body": "Lunch?"}]},
            "answers": [
                {"m.id": "a", "m.text": [{"body": "Pizza"}]},
                {"m.id": "b", "m.text": [{"body": "Tacos"}]},
                {"m.id": "c", "m.text": [{"body": "Soup"}]},
            ],
        },
    }


def wire_event(
    event_id: str,
    content: dict[str, Any],
    *,
    event_type: str = UNSTABLE_POLL_START_TYPE,
    sender: str = "@alice:example.org",
    ts: int = 10,
) -> dict[str, Any]:
    """Return a timeline envelope without any SDK-specific fields."""
    return {"type": event_type, "event_id": event_id, "sender": sender, "origin_server_ts": ts, "content": content}


def build_poll_response_content(
    poll_id: str,
    answer_ids: Sequence[str],
    *,
    event_type: str = UNSTABLE_POLL_RESPONSE_TYPE,
) -> dict[str, object]:
    """Build a reference response, preserving an explicit empty retraction."""
    content: dict[str, object] = {"m.relates_to": {"rel_type": "m.reference", "event_id": poll_id}}
    if event_type == STABLE_POLL_RESPONSE_TYPE:
        content["m.selections"] = list(answer_ids)
    else:
        content[UNSTABLE_POLL_RESPONSE_TYPE] = {"answers": list(answer_ids)}
    return content


async def admit_live(store: PrincipalStore, *sources: dict[str, Any], room_id: str, self_sender: str) -> None:
    """Admit timeline events that must all be accepted by live ingestion."""
    for source in sources:
        views = ingestion_timeline_views(
            room_id=room_id,
            source=source,
            self_sender=self_sender,
            provenance=nio.TimelineEventProvenance.LIVE,
        )
        assert views is not None
        await store.admit(*views)
