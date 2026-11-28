"""Primary-owned mailboxes for steering a managed subagent's current turn."""

from __future__ import annotations

import re
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from threading import Lock
from typing import TYPE_CHECKING, Literal

from mindroom.redaction import redact_sensitive_text
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from pathlib import Path

    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

MAX_STEERING_CHARS = 4_000
MAX_PENDING_STEERS = 5
MAX_TOTAL_STEERS_PER_TURN = 20
STEERING_UNAVAILABLE = "Subagent ID is not available in this conversation."
STEERING_ID_PATTERN = re.compile(r"[a-f0-9]{8,32}")


def canonical_steering_owner(identity: ToolExecutionIdentity) -> dict[str, object]:
    """Bind to the resolved conversation, independent of the source event's raw thread ID."""
    return serialize_tool_execution_identity(replace(identity, thread_id=identity.resolved_thread_id))


@dataclass(frozen=True, slots=True)
class SteeringNote:
    """A redacted parent message addressed to one live turn."""

    seq: int
    message: str
    caller_agent_name: str
    created_at: str


@dataclass(frozen=True, slots=True)
class SteeringReceipt:
    """Proof of enqueue, not of delivery to the model."""

    subagent_id: str
    seq: int
    pending_count: int
    child_status: Literal["running", "awaiting_approval"]


@dataclass(slots=True)
class SteeringChannel:
    """A bounded mailbox whose enqueue and end-of-turn decision are mutually exclusive."""

    subagent_id: str
    delegation_id: str
    child_agent_name: str
    caller_agent_name: str
    owner: dict[str, object]
    depth: int
    storage_bindings: dict[str, dict[str, object]]
    _pending: deque[SteeringNote] = field(default_factory=deque, init=False)
    _next_seq: int = field(default=1, init=False)
    _awaiting_approval: bool = field(default=False, init=False)
    _closed: bool = field(default=False, init=False)
    _lock: Lock = field(default_factory=Lock, init=False)

    def enqueue(self, message: str) -> SteeringReceipt | Literal["closed", "full", "limit"]:
        """Queue a redacted note, or refuse without consuming a sequence number."""
        with self._lock:
            if self._closed:
                return "closed"
            if len(self._pending) >= MAX_PENDING_STEERS:
                return "full"
            if self._next_seq > MAX_TOTAL_STEERS_PER_TURN:
                return "limit"
            seq = self._next_seq
            message = redact_sensitive_text(message.strip())
            self._pending.append(SteeringNote(seq, message, self.caller_agent_name, datetime.now(UTC).isoformat()))
            self._next_seq += 1
            return SteeringReceipt(self.subagent_id, seq, len(self._pending), self.child_status)

    def drain(self) -> tuple[SteeringNote, ...]:
        """Take all pending notes, in enqueue order."""
        with self._lock:
            notes = tuple(self._pending)
            self._pending.clear()
            return notes

    def try_close_if_empty(self) -> bool:
        """Close only if the child has no unread steering it can still process."""
        with self._lock:
            if self._pending:
                return False
            self._closed = True
            return True

    def seal(self) -> None:
        """Stop accepting steering without discarding pending notes."""
        with self._lock:
            self._closed = True

    def close(self) -> tuple[SteeringNote, ...]:
        """Stop accepting steering and collect undelivered notes."""
        with self._lock:
            self._closed = True
            notes = tuple(self._pending)
            self._pending.clear()
            return notes

    def set_awaiting_approval(self, awaiting: bool) -> None:
        """Publish whether the child must wait for approval before reading its mail."""
        with self._lock:
            self._awaiting_approval = awaiting

    @property
    def child_status(self) -> Literal["running", "awaiting_approval"]:
        """Return the child's status for an enqueue receipt."""
        return "awaiting_approval" if self._awaiting_approval else "running"


_channels: dict[tuple[Path, str], SteeringChannel] = {}
_registry_lock = Lock()


@contextmanager
def steering_channel(
    *,
    storage_root: Path,
    subagent_id: str,
    delegation_id: str,
    child_agent_name: str,
    caller_agent_name: str,
    owner: ToolExecutionIdentity,
    caller_depth: int,
    storage_bindings: dict[str, dict[str, object]],
) -> Iterator[SteeringChannel]:
    """Expose the mailbox for precisely the lifetime of its managed child job."""
    key = (storage_root.resolve(), subagent_id)
    channel = SteeringChannel(
        subagent_id,
        delegation_id,
        child_agent_name,
        caller_agent_name,
        canonical_steering_owner(owner),
        caller_depth,
        storage_bindings,
    )
    with _registry_lock:
        _channels[key] = channel
    try:
        yield channel
    finally:
        channel.close()
        with _registry_lock:
            if _channels.get(key) is channel:
                del _channels[key]


def active_steering_channel(storage_root: Path, *, subagent_id: str, delegation_id: str) -> SteeringChannel | None:
    """Find the channel for this exact child turn, not another turn of the same subagent."""
    key = (storage_root.resolve(), subagent_id)
    with _registry_lock:
        channel = _channels.get(key)
        return channel if channel is not None and channel.delegation_id == delegation_id else None


def find_owned_steering_channel(
    storage_root: Path,
    subagent_id: str,
    *,
    owner: ToolExecutionIdentity,
    caller_depth: int,
) -> SteeringChannel | tuple[str, ...] | None:
    """Resolve a full ID or unique prefix among this caller's active children only."""
    if not STEERING_ID_PATTERN.fullmatch(subagent_id):
        return None
    root, canonical = storage_root.resolve(), canonical_steering_owner(owner)
    with _registry_lock:
        matches = [
            channel
            for (path, child_id), channel in _channels.items()
            if path == root
            and child_id.startswith(subagent_id)
            and (channel.owner, channel.caller_agent_name, channel.depth) == (canonical, owner.agent_name, caller_depth)
        ]
    if len(matches) > 1:
        return tuple(sorted(channel.subagent_id for channel in matches))
    return matches[0] if matches else None


def format_steering_message(notes: Sequence[SteeringNote]) -> str:
    """Wrap the queued messages as an attributed input for the child."""
    return "\n\n".join(f"[PARENT STEERING UPDATE from {note.caller_agent_name}]\n{note.message}" for note in notes)
