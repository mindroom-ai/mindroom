"""Physical addresses for legacy tasks and generation-qualified schedule slots."""

from __future__ import annotations

import hashlib
import json
import re
from base64 import urlsafe_b64encode
from secrets import token_urlsafe

from mindroom.matrix_content_keys import SCHEDULED_SLOT_EVENT_TYPE, SCHEDULED_TASK_EVENT_TYPE

__all__ = ["SETTLED_SCHEDULE_STATUSES", "migrated_slot_id", "new_slot_task_id", "schedule_address"]

SETTLED_SCHEDULE_STATUSES = frozenset({"completed", "cancelled", "failed"})
# Tokens can contain underscores, so this must not be parsed by splitting on them.
_SLOT_ID = re.compile(r"s1_([A-Za-z0-9_-]{16})_[A-Za-z0-9_-]{16}")


def schedule_address(task_id: str) -> tuple[str, str]:
    """Return the Matrix state type and key for a logical task ID, never for a bare slot key."""
    match = _SLOT_ID.fullmatch(task_id)
    if match is not None:
        return SCHEDULED_SLOT_EVENT_TYPE, f"v1:{match[1]}"
    return SCHEDULED_TASK_EVENT_TYPE, task_id


def migrated_slot_id(room_id: str, legacy_id: str) -> str:
    """Derive the full generation paired with a dedicated key, as in Chat's schedule contract."""
    key = json.dumps(["mindroom.schedule.upgrade.v1", room_id, legacy_id]).encode()
    digest = hashlib.sha256(key).digest()
    return f"s1_{urlsafe_b64encode(digest[:12]).decode()}_{urlsafe_b64encode(digest[12:24]).decode()}"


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
