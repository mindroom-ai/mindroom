"""Recognise the content marker that says an agent wrote a Matrix event."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mindroom.constants import AGENT_AUTHORED_KEY

__all__ = ["carries_agent_authored_marker", "stamp_agent_authored"]


def stamp_agent_authored(content: dict[Any, Any], agent_user_id: str) -> dict[Any, Any]:
    """Mark a copy of the event, including the replacement content of an edit."""
    stamped = {**content, AGENT_AUTHORED_KEY: agent_user_id}
    if isinstance(new_content := content.get("m.new_content"), dict):
        stamped["m.new_content"] = {**new_content, AGENT_AUTHORED_KEY: agent_user_id}
    return stamped


def carries_agent_authored_marker(content: Mapping[str, object]) -> bool:
    """Return whether this content, or an edit's replacement content, carries the agent-authored marker.

    Only the key's presence counts: the marker can only take authority away, so no value of it needs trusting.

    ``m.new_content`` is the layer conversation history keeps of an edit, so a sender must put the key on both layers
    of an edit: a marker only on the wrapper is seen at admission and nowhere after, and an edit too long for one event
    gets a new wrapper that mirrors ``m.new_content`` alone. A long message's marker is its event's: reading its
    uploaded full text neither adds one nor removes it.
    """
    if AGENT_AUTHORED_KEY in content:
        return True
    new_content = content.get("m.new_content")
    return isinstance(new_content, Mapping) and AGENT_AUTHORED_KEY in new_content
