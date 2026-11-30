"""Pure authorization policy for thread-export targets.

Removal of previously exported data is a retraction action, so it may only follow a definitive
authorization answer: the target no longer accepts the room's source category, or a successful
membership lookup proves the scoped user is not a member. When authorization cannot be verified
(membership lookup errors, account failures), targets keep their existing exports and simply skip
the room for that pass; a transient homeserver error must never destroy authorized data.
Each target may retract data only from an output directory it exclusively owns, so enabled targets
whose resolved directories overlap by equality or nesting are all skipped before Matrix work.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from urllib.parse import unquote

from mindroom.matrix.state import resolve_room_id
from mindroom.room_model_policy import RoomLockState, room_lock_state
from mindroom.room_settings import room_history_cutoff_ms

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.thread_export.models import ThreadExportRoom, ThreadExportTarget


def target_accepts_room(
    target: ThreadExportTarget,
    room: ThreadExportRoom,
    lock: RoomLockState = RoomLockState.UNLOCKED,
) -> bool:
    """Return whether one target includes the room's source category and the room is not known locked."""
    return lock is not RoomLockState.LOCKED and (target.include_invited_rooms or not room.invited)


def export_room_is_unlocked(
    config: Config,
    runtime_paths: RuntimePaths,
    directory: str,
    refresh: Callable[[str], None] | None = None,
) -> bool:
    """Authorize a room directory before reading its worker-writable index or thread files."""
    return unlocked_export_cutoff_ms(config, runtime_paths, directory, refresh) is not None


def unlocked_export_cutoff_ms(
    config: Config,
    runtime_paths: RuntimePaths,
    directory: str,
    refresh: Callable[[str], None] | None = None,
) -> int | None:
    """Return the room's history cutoff (zero if none), or None if it is not verified unlocked."""
    room_id = resolve_room_id(unquote(directory), runtime_paths)
    if not room_id.startswith("!"):
        return None
    if refresh is not None:
        refresh(room_id)
    if room_lock_state(config, runtime_paths, room_id, require_observed=True) is not RoomLockState.UNLOCKED:
        return None
    return room_history_cutoff_ms(runtime_paths, room_id) or 0
