"""The status each person has now, one record per person in a primary-only file."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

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
    """What a person is up to, until when, and the agent that set it, or None when the person did."""

    text: str
    expires_at: datetime
    set_by_agent: str | None


def new_status(text: str, length: timedelta, *, set_by_agent: str | None = None) -> PersonalStatus:
    """Return a status that starts now, or raise ValueError saying which limit it breaks."""
    text = text.strip()
    if len(text.splitlines()) != 1 or len(text) > _MAX_CHARACTERS:
        msg = "A status is one line of 1 to 200 characters."
        raise ValueError(msg)
    if not timedelta(minutes=1) <= length <= _MAX_LENGTH:
        msg = "A status lasts 1 minute to 7 days."
        raise ValueError(msg)
    return PersonalStatus(text, (datetime.now(UTC) + length).replace(microsecond=0), set_by_agent)


def _path(runtime_paths: RuntimePaths) -> Path:
    return tracking_dir(runtime_paths) / "personal_status.json"


def _is_valid(_user_id: str, record: dict[object, object]) -> bool:
    expires_at = record.get("expires_at")
    try:
        return (
            isinstance(record.get("text"), str)
            and isinstance(record.get("set_by_agent", ""), str)
            and isinstance(expires_at, str)
            and datetime.fromisoformat(expires_at).tzinfo is not None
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
    return PersonalStatus(record["text"], datetime.fromisoformat(record["expires_at"]), record.get("set_by_agent"))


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
            records[user_id] = {"text": status.text, "expires_at": status.expires_at.isoformat()}
            if status.set_by_agent is not None:
                records[user_id]["set_by_agent"] = status.set_by_agent
        if records != stored:
            write_override_records(path, records)
    return True
