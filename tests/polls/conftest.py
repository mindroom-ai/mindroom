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
