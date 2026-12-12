"""Common MSC3381 wire fixtures."""

from __future__ import annotations

from typing import Any

import pytest

from mindroom.matrix.event_types import UNSTABLE_POLL_START_TYPE
from mindroom.matrix.polls import PollAnswer, PollStart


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
