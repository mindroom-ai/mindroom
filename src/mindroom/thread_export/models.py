"""Typed records shared across thread-export collaborators."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path  # noqa: TC003 - dataclass is also the API response schema
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import nio

    from mindroom.agent_reply_membership import AgentReplyMembershipIndex
    from mindroom.thread_export.execution import ExportedThreads
    from mindroom.thread_export.projected_history import ProjectedThreadReader

__all__ = [
    "ThreadExportAccumulator",
    "ThreadExportGroup",
    "ThreadExportRoom",
    "ThreadExportSource",
    "ThreadExportStats",
    "ThreadExportTarget",
    "failure_for_room",
    "failure_for_target",
]


@dataclass(frozen=True)
class ThreadExportRoom:
    """One Matrix room selected for thread export."""

    key: str
    room_id: str
    alias: str
    name: str
    invited: bool = False


@dataclass(frozen=True)
class _ThreadExportFailure:
    """One target, room, or thread export failure."""

    room_key: str | None
    room_id: str | None
    thread_id: str | None
    error: str


def failure_for_room(
    room: ThreadExportRoom,
    error: str,
    *,
    thread_id: str | None = None,
) -> _ThreadExportFailure:
    """Build one room- or thread-scoped export failure."""
    return _ThreadExportFailure(
        room_key=room.key,
        room_id=room.room_id,
        thread_id=thread_id,
        error=error,
    )


def failure_for_target(error: str) -> _ThreadExportFailure:
    """Build one target-scoped export failure."""
    return _ThreadExportFailure(
        room_key=None,
        room_id=None,
        thread_id=None,
        error=error,
    )


@dataclass(frozen=True)
class ThreadExportStats:
    """Summary for one export pass."""

    output_dir: Path
    rooms_exported: int = 0
    threads_seen: int = 0
    threads_exported: int = 0
    threads_unchanged: int = 0
    truncated_rooms: int = 0
    failed_items: tuple[_ThreadExportFailure, ...] = field(default_factory=tuple)

    @property
    def failures(self) -> int:
        """Return failed target, room, or thread count."""
        return len(self.failed_items)


@dataclass(frozen=True)
class ThreadExportTarget:
    """One export destination and its optional room-membership scope."""

    output_dir: Path
    required_member_user_ids: tuple[str, ...] = ()
    include_invited_rooms: bool = True
    trusted_root: Path | None = None


@dataclass
class ThreadExportAccumulator:
    """Mutable statistics and reconciliation state for one export target."""

    target: ThreadExportTarget
    rooms_exported: int = 0
    threads_seen: int = 0
    threads_exported: int = 0
    threads_unchanged: int = 0
    truncated_rooms: int = 0
    failed_items: list[_ThreadExportFailure] = field(default_factory=list)
    retained_room_keys: set[str] = field(default_factory=set)

    def stats(self) -> ThreadExportStats:
        """Return the immutable public statistics for this target."""
        return ThreadExportStats(
            output_dir=self.target.output_dir,
            rooms_exported=self.rooms_exported,
            threads_seen=self.threads_seen,
            threads_exported=self.threads_exported,
            threads_unchanged=self.threads_unchanged,
            truncated_rooms=self.truncated_rooms,
            failed_items=tuple(self.failed_items),
        )


@dataclass(frozen=True)
class ThreadExportGroup:
    """Rooms to read through one running entity, or one room through its steward when ``entity_name`` is None."""

    rooms: tuple[ThreadExportRoom, ...]
    entity_name: str | None


@dataclass(frozen=True)
class ThreadExportSource:
    """Rooms readable through one live Matrix client and projection view.

    ``entity_name`` owns the client, and ``membership_index`` authorizes the
    thread titles people set, so exported summaries match that entity's thread listings.
    ``target_output_dirs=None`` preserves the all-target fan-out used by
    administrative exports; workspace sources name only their own targets.
    ``exported`` holds what earlier passes wrote, so unchanged threads are skipped.
    """

    client: nio.AsyncClient
    reader: ProjectedThreadReader
    rooms: tuple[ThreadExportRoom, ...]
    entity_name: str
    membership_index: AgentReplyMembershipIndex
    target_output_dirs: tuple[Path, ...] | None = None
    exported: ExportedThreads | None = None
