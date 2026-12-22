"""The status each person has now, one record per person in a primary-only file."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from urllib.parse import quote

from mindroom.constants import tracking_dir
from mindroom.durable_write import load_cached_override_records, write_override_records
from mindroom.file_locks import advisory_file_lock

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.durable_write import OverrideRecord

__all__ = ["DEFAULT_LENGTH", "PersonalStatus", "new_status", "read_status", "save_status"]

DEFAULT_LENGTH = timedelta(hours=2)
_MAX_LENGTH = timedelta(days=7)
_MAX_CHARACTERS = 200


@dataclass(frozen=True, slots=True)
class PersonalStatus:
    """What a person is up to and until when.

    ``set_by_agent`` is None when the person set it, and ``source_url`` when no message did, as in MindRoom Chat.
    """

    text: str
    expires_at: datetime
    set_at: datetime
    set_by_agent: str | None
    source_url: str | None


def new_status(
    text: str,
    length: timedelta,
    *,
    set_by_agent: str | None = None,
    room_id: str | None = None,
    event_id: str | None = None,
) -> PersonalStatus:
    """Return a status that starts now, set from that message, or raise ValueError saying which limit it breaks."""
    text = text.strip()
    if len(text.splitlines()) != 1 or len(text) > _MAX_CHARACTERS:
        msg = "A status is one line of 1 to 200 characters."
        raise ValueError(msg)
    if not timedelta(minutes=1) <= length <= _MAX_LENGTH:
        msg = "A status lasts 1 minute to 7 days."
        raise ValueError(msg)
    now = datetime.now(UTC)
    end, set_at = (time.replace(microsecond=0) for time in (now + length, now))
    source_url = (
        f"https://matrix.to/#/{quote(room_id, safe='!:')}/{quote(event_id, safe='$:')}"
        if room_id and event_id
        else None
    )
    return PersonalStatus(text, end, set_at, set_by_agent, source_url)


def _path(runtime_paths: RuntimePaths) -> Path:
    return tracking_dir(runtime_paths) / "personal_status.json"


def _is_valid(_user_id: str, record: dict[object, object]) -> bool:
    times = record.get("expires_at"), record.get("set_at")
    try:
        return all(isinstance(record.get(key, ""), str) for key in ("set_by_agent", "source_url")) and (
            isinstance(record.get("text"), str)
            and all(isinstance(time, str) and datetime.fromisoformat(time).tzinfo is not None for time in times)
        )
    except ValueError:
        return False


def _is_active(record: OverrideRecord) -> bool:
    return datetime.fromisoformat(record["expires_at"]) > datetime.now(UTC)


def read_status(runtime_paths: RuntimePaths, user_id: str) -> PersonalStatus | None:
    """Return the person's status, or None when there is none or it ended."""
    record = load_cached_override_records(_path(runtime_paths), _is_valid, user_id).get(user_id)
    if record is None or not _is_active(record):
        return None
    return PersonalStatus(
        record["text"],
        datetime.fromisoformat(record["expires_at"]),
        datetime.fromisoformat(record["set_at"]),
        record.get("set_by_agent"),
        record.get("source_url"),
    )


def save_status(runtime_paths: RuntimePaths, user_id: str, status: PersonalStatus | None, *, by_agent: bool) -> bool:
    """Replace or, with None, clear the person's status; return False when an agent may not, as the person set it."""
    path = _path(runtime_paths)
    with advisory_file_lock(path.with_suffix(".lock")):
        stored = load_cached_override_records(path, _is_valid, for_update=True)
        records = {owner: record for owner, record in stored.items() if _is_active(record)}
        current = records.pop(user_id, None)
        if by_agent and current is not None and "set_by_agent" not in current:
            return False
        if status is not None:
            records[user_id] = {
                "text": status.text,
                "expires_at": status.expires_at.isoformat(),
                "set_at": status.set_at.isoformat(),
            }
            if status.set_by_agent is not None:
                records[user_id]["set_by_agent"] = status.set_by_agent
            if status.source_url is not None:
                records[user_id]["source_url"] = status.source_url
        if records != stored:
            write_override_records(path, records)
    return True
