"""Bounded steering mailboxes for live turns and lookup for managed subagents."""

from __future__ import annotations

import asyncio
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
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = [
    "MAX_PENDING_STEERS",
    "MAX_STEERING_CHARS",
    "MAX_TOTAL_STEERS_PER_TURN",
    "STEERING_UNAVAILABLE",
    "SteeringChannel",
    "SteeringMailbox",
    "SteeringNote",
    "SteeringReceipt",
    "find_owned_steering_channel",
    "format_steering_message",
    "steering_channel",
]

MAX_STEERING_CHARS = 4_000
MAX_PENDING_STEERS = 5
MAX_TOTAL_STEERS_PER_TURN = 20
STEERING_UNAVAILABLE = "Subagent ID is not available in this conversation."
_STEERING_ID_PATTERN = re.compile(r"[a-f0-9]{8,32}")

type _ChildStatus = Literal["running", "awaiting_approval"]


def _canonical_steering_owner(identity: ToolExecutionIdentity) -> dict[str, object]:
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
    child_status: _ChildStatus


type _Rejection = Literal["closed", "full", "limit"]


@dataclass(slots=True)
class SteeringMailbox[Note]:
    """A bounded, ordered mailbox whose enqueue and close are mutually exclusive."""

    _pending: deque[Note] = field(default_factory=deque, init=False)
    _next_seq: int = field(default=1, init=False)
    _closed: bool = field(default=False, init=False)
    _lock: Lock = field(default_factory=Lock, init=False)

    def enqueue_note(self, message: str, make_note: Callable[[int, str], Note]) -> tuple[int, int] | _Rejection:
        """Queue a redacted note and return its sequence and pending count, or the refusal."""
        with self._lock:
            if self._closed:
                return "closed"
            if len(self._pending) >= MAX_PENDING_STEERS:
                return "full"
            if self._next_seq > MAX_TOTAL_STEERS_PER_TURN:
                return "limit"
            seq = self._next_seq
            self._pending.append(make_note(seq, redact_sensitive_text(message.strip())))
            self._next_seq += 1
            return seq, len(self._pending)

    def peek(self) -> tuple[Note, ...]:
        """Snapshot unread notes without acknowledging them."""
        with self._lock:
            return tuple(self._pending)

    def drain(self, count: int | None = None) -> tuple[Note, ...]:
        """Take the oldest notes, or all of them when no count is given."""
        with self._lock:
            size = len(self._pending)
            return tuple(self._pending.popleft() for _ in range(size if count is None else min(count, size)))

    @property
    def has_pending(self) -> bool:
        """Whether a note is queued for the next request."""
        with self._lock:
            return bool(self._pending)

    @property
    def closed(self) -> bool:
        """Whether this mailbox no longer accepts notes."""
        with self._lock:
            return self._closed

    def try_close_if_empty(self) -> bool:
        """Close only if the turn has no unread steering it can still process."""
        with self._lock:
            if self._pending:
                return False
            self._closed = True
            return True

    def seal(self) -> None:
        """Stop accepting steering without discarding pending notes."""
        with self._lock:
            self._closed = True

    def close(self) -> tuple[Note, ...]:
        """Stop accepting steering and collect undelivered notes."""
        with self._lock:
            self._closed = True
            notes = tuple(self._pending)
            self._pending.clear()
            return notes


@dataclass(slots=True)
class SteeringChannel(SteeringMailbox[SteeringNote]):
    """A steering mailbox registered to a managed subagent and its owner."""

    subagent_id: str
    child_agent_name: str
    caller_agent_name: str
    owner: dict[str, object]
    depth: int
    storage_bindings: dict[str, dict[str, object]]
    status_provider: Callable[[], _ChildStatus] | None = None
    model_provider: Callable[[], str | None] | None = None
    released: asyncio.Event = field(default_factory=asyncio.Event, init=False)

    def enqueue(self, message: str) -> SteeringReceipt | _Rejection:
        """Queue a note and return its receipt to the subagent's owner."""
        admitted = self.enqueue_note(
            message,
            lambda seq, text: SteeringNote(seq, text, self.caller_agent_name, datetime.now(UTC).isoformat()),
        )
        if isinstance(admitted, str):
            return admitted
        self.released.set()
        seq, pending = admitted
        return SteeringReceipt(self.subagent_id, seq, pending, self.child_status)

    @property
    def child_status(self) -> _ChildStatus:
        """Read the owning job's current status for an enqueue receipt."""
        return self.status_provider() if self.status_provider is not None else "running"

    @property
    def requested_model_name(self) -> str | None:
        """Read the child's current requested model, which can change between requests."""
        return self.model_provider() if self.model_provider is not None else None


_channels: dict[tuple[Path, str], SteeringChannel] = {}
_registry_lock = Lock()


@contextmanager
def steering_channel(
    *,
    storage_root: Path,
    subagent_id: str,
    child_agent_name: str,
    caller_agent_name: str,
    owner: ToolExecutionIdentity,
    caller_depth: int,
    storage_bindings: dict[str, dict[str, object]],
    status_provider: Callable[[], _ChildStatus] | None = None,
    model_provider: Callable[[], str | None] | None = None,
) -> Iterator[SteeringChannel]:
    """Expose the mailbox for precisely the lifetime of its managed child job."""
    key = (storage_root.resolve(), subagent_id)
    channel = SteeringChannel(
        subagent_id,
        child_agent_name,
        caller_agent_name,
        _canonical_steering_owner(owner),
        caller_depth,
        storage_bindings,
        status_provider,
        model_provider,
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


def find_owned_steering_channel(
    storage_root: Path,
    subagent_id: str,
    *,
    owner: ToolExecutionIdentity,
    caller_depth: int,
) -> SteeringChannel | tuple[str, ...] | None:
    """Resolve a full ID or unique prefix among this caller's active children only."""
    if not _STEERING_ID_PATTERN.fullmatch(subagent_id):
        return None
    root, canonical = storage_root.resolve(), _canonical_steering_owner(owner)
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
