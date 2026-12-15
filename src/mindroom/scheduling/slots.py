"""Physical addresses for generation-qualified schedule slots."""

from __future__ import annotations

import hashlib
import json
import re
from base64 import urlsafe_b64encode
from secrets import token_urlsafe

from mindroom.matrix_content_keys import SCHEDULED_SLOT_EVENT_TYPE

__all__ = [
    "SETTLED_SCHEDULE_STATUSES",
    "is_slot_task_id",
    "migrated_slot_id",
    "new_slot_task_id",
    "schedule_address",
    "slot_id_for_handle",
]

SETTLED_SCHEDULE_STATUSES = frozenset({"completed", "cancelled", "failed"})
# Tokens can contain underscores, so this must not be parsed by splitting on them.
_SLOT_ID = re.compile(r"s1_([A-Za-z0-9_-]{16})_[A-Za-z0-9_-]{16}")


def is_slot_task_id(task_id: str) -> bool:
    """Recognize a full slot generation, not a bare physical key."""
    return _SLOT_ID.fullmatch(task_id) is not None


def schedule_address(task_id: str) -> tuple[str, str]:
    """Return the physical address of a full slot generation."""
    match = _SLOT_ID.fullmatch(task_id)
    if match is None:
        msg = f"Not a schedule slot generation: {task_id!r}"
        raise ValueError(msg)
    return SCHEDULED_SLOT_EVENT_TYPE, f"v1:{match[1]}"


def migrated_slot_id(room_id: str, old_id: str) -> str:
    """Derive both tokens of the sole generation an old handle can name."""
    key = json.dumps(["mindroom.schedule.upgrade.v1", room_id, old_id]).encode()
    digest = hashlib.sha256(key).digest()
    slot, generation = (urlsafe_b64encode(part).decode() for part in (digest[:12], digest[12:24]))
    return f"s1_{slot}_{generation}"


def slot_id_for_handle(room_id: str, task_id: str) -> str:
    """Resolve a handle to one generation, never to the key's current occupant."""
    return task_id if is_slot_task_id(task_id) else migrated_slot_id(room_id, task_id)


def new_slot_task_id(*, reuse: str | None = None) -> str:
    """Draw a generation ID, keeping its slot token only when reusing a settled slot."""
    if reuse is None:
        slot = token_urlsafe(12)
    else:
        match = _SLOT_ID.fullmatch(reuse)
        assert match is not None
        slot = match[1]
    while (task_id := f"s1_{slot}_{token_urlsafe(12)}") == reuse:
        pass
    return task_id
