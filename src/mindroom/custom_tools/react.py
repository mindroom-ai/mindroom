"""A reaction-only tool: add an emoji to a message in the current room and nothing else."""

from __future__ import annotations

import nio

from mindroom.custom_tools.matrix_conversation_operations import MatrixMessageOperations
from mindroom.custom_tools.matrix_message import MatrixMessageTools
from mindroom.custom_tools.room_read_history import read_room_history_window
from mindroom.custom_tools.tool_payloads import custom_tool_payload, tool_context_or_error
from mindroom.matrix.event_info import origin_server_ts_from_event_source
from mindroom.tool_system.authoring import Toolkit

__all__ = ["ReactTools", "reaction_key_error"]

# A cap of 8 characters keeps a reaction key short, not text-free: a short word still fits.
# A few long emoji sequences, such as a couple with skin tones, are refused.
_MAX_KEY_CHARACTERS = 8


def _payload(status: str, **kwargs: object) -> str:
    return custom_tool_payload("react", status, **kwargs)


def reaction_key_error(emoji: str) -> str | None:
    """Return why ``emoji`` cannot be a reaction key, or None when it can.

    A reaction acknowledges a message, so a key longer than the cap, or with spaces in it, is refused.
    """
    if not emoji:
        return "emoji must be a non-empty string."
    if len(emoji) > _MAX_KEY_CHARACTERS or any(character.isspace() for character in emoji):
        return f"emoji must be one emoji, at most {_MAX_KEY_CHARACTERS} characters and without spaces."
    return None


async def _event_error(
    client: nio.AsyncClient,
    room_id: str,
    event_id: str,
    *,
    restricted: bool,
) -> tuple[str | None, int | float | None]:
    """Return a lookup error or the timestamp of the event in this room.

    Only a definite not-found says the event is elsewhere; any other failure may pass on a retry.
    """
    found = await client.room_get_event(room_id, event_id)
    if isinstance(found, nio.RoomGetEventResponse):
        return None, origin_server_ts_from_event_source(found.event.source)
    if isinstance(found, nio.RoomGetEventError):
        if restricted and found.status_code in {"M_NOT_FOUND", "M_FORBIDDEN"}:
            return "Target event is unavailable.", None
        if found.status_code == "M_NOT_FOUND":
            return f"Event {event_id} is not in this room.", None
    return "Could not verify the event; try again.", None


class ReactTools(Toolkit):
    """React to messages in the current room; unlike matrix_message, it cannot send, edit, or read."""

    offer_output_path = False

    def __init__(self) -> None:
        self._operations = MatrixMessageOperations()
        super().__init__(name="react", tools=[self.react])

    async def react(self, event_id: str, emoji: str) -> str:
        """React to a message in the current room with an emoji.

        Args:
            event_id: Event ID of the message to react to; it must be in the current room.
            emoji: The reaction emoji, such as 👍, at most 8 characters and without spaces.

        """
        if isinstance(context := tool_context_or_error(_payload, "React"), str):
            return context
        event_id = event_id.strip()
        emoji = emoji.strip()
        if not event_id:
            return _payload("error", message="event_id must be a non-empty string.")
        if (key_error := reaction_key_error(emoji)) is not None:
            return _payload("error", message=key_error)
        room_id = context.room_id
        window = await read_room_history_window(context, room_id)
        # A failed event lookup spends none of the budget below.
        lookup_error, timestamp = await _event_error(
            context.client,
            room_id,
            event_id,
            restricted=not window.is_unrestricted,
        )
        if lookup_error is not None or not await window.allows_timestamp(timestamp):
            return _payload("error", room_id=room_id, message=lookup_error or "Target event is unavailable.")
        # Shares matrix_message's per-room budget, so reacting is no way around it.
        if (rate_error := MatrixMessageTools._check_rate_limit(context, room_id)) is not None:
            return _payload("error", room_id=room_id, message=rate_error)
        result = await self._operations._message_react(
            context,
            message=emoji,
            room_id=room_id,
            thread_id=None,
            event_id=event_id,
            target_timestamp=timestamp,
            history_window=window,
        )
        return _payload(result.status, **result.fields)
