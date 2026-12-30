"""Chat handling for `/now`, which shows, sets, or clears the sender's personal status."""

from __future__ import annotations

import re
from datetime import timedelta
from typing import TYPE_CHECKING

from mindroom.personal_status.store import DEFAULT_LENGTH, new_status, read_status, save_status
from mindroom.requester_identity import canonical_human_requester_id
from mindroom.timestamp_formatting import format_timestamp_ms

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths

__all__ = ["handle_now_command"]

_USAGE = (
    "Use `/now on my way 45m` to set your status (`2h`, `1h30m` and `1d` work too, 2 hours when left out), "
    "`/now clear` to remove it, or `/now` to show it."
)
_LENGTH = re.compile(r"(?:^|\s)(?=\d)(?:(\d{1,5})d)?(?:(\d{1,5})h)?(?:(\d{1,5})m)?$", re.IGNORECASE)


def _split_length(text: str) -> tuple[str, timedelta]:
    """Split a trailing length such as `45m`, `2h`, `1h30m` or `1d` from the status text before it."""
    match = _LENGTH.search(text)
    if match is None:
        return text, DEFAULT_LENGTH
    days, hours, minutes = (int(part or 0) for part in match.groups())
    return text[: match.start()], timedelta(days=days, hours=hours, minutes=minutes)


def handle_now_command(
    args_text: str,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    requester_user_id: str,
    room_id: str,
    event_id: str,
) -> str:
    """Show, set, or clear the requester's own status, set from message ``event_id``, and return the reply."""
    owner = canonical_human_requester_id(requester_user_id, config, runtime_paths)
    if owner is None:
        return "❌ Only a person has a status."
    try:
        if args_text.lower() == "clear":
            save_status(runtime_paths, owner, None, by_agent=False)
            return "✅ Your status is cleared."
        if args_text:
            status = new_status(*_split_length(args_text), room_id=room_id, event_id=event_id)
            save_status(runtime_paths, owner, status, by_agent=False)
    except ValueError as exc:
        return f"❌ {exc}\n\n{_USAGE}"
    except OSError:
        return "❌ Your status could not be saved."
    status = read_status(runtime_paths, owner)
    if status is None:
        return f"You have no status.\n\n{_USAGE}"
    until, set_at = (
        format_timestamp_ms(time.timestamp() * 1000, timezone=config.timezone)
        for time in (status.expires_at, status.set_at)
    )
    reply = f"Your status is **{status.text}** until {until}."
    source = f" from [this message]({status.source_url})" if status.source_url is not None else ""
    return reply if args_text else f"{reply} {status.set_by_agent or 'You'} set it at {set_at}{source}."
