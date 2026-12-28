"""Bounded steering mailboxes for live turns and lookup for managed subagents."""

from __future__ import annotations

import asyncio
import json
import re
from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from threading import Lock
from typing import TYPE_CHECKING, Literal

from mindroom.redaction import redact_sensitive_text
from mindroom.tool_system.worker_routing import serialize_tool_execution_identity

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence
    from pathlib import Path

    from mindroom.delegation.policy import SteeringDispatchSnapshot
    from mindroom.llm.messages import Message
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
    "find_steering_channel",
    "format_steering_message",
    "retained_parent_steering",
    "steering_channel",
    "valid_steering_id",
]

MAX_STEERING_CHARS = 4_000
MAX_PENDING_STEERS = 5
MAX_TOTAL_STEERS_PER_TURN = 20
STEERING_UNAVAILABLE = "Subagent ID is not available in this conversation."
_STEERING_ID_PATTERN = re.compile(r"[a-f0-9]{8,32}")
_PARENT_HEADER = "[PARENT STEERING UPDATE from "

type _DelegationGrant = Literal["delegate", "workflow"]
type _ChildStatus = Literal["running", "awaiting_approval"]


def _canonical_steering_owner(identity: ToolExecutionIdentity) -> dict[str, object]:
    """Bind to the resolved conversation, independent of the source event's raw thread ID."""
    return serialize_tool_execution_identity(replace(identity, thread_id=identity.resolved_thread_id))


def valid_steering_id(value: str) -> bool:
    """Whether a subagent ID or prefix is well formed."""
    return _STEERING_ID_PATTERN.fullmatch(value) is not None


@dataclass(frozen=True, slots=True)
class SteeringNote:
    """A redacted message addressed to one live turn.

    The approved model pair and destination record what dispatch policy saw when the note was queued.
    Destination settings are only kept in the live mailbox, never serialized.
    """

    seq: int
    message: str
    caller_agent_name: str
    created_at: str
    sender_id: str = ""
    sender_title: str = ""
    approved_requested_model: str | None = None
    approved_resolved_model: str | None = None
    approved_destination: tuple[object, ...] | None = field(default=None, repr=False)
    caller_depth: int = 0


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

    _pending: deque[tuple[str, Note]] = field(default_factory=deque, init=False)
    _sent: Counter[str] = field(default_factory=Counter, init=False)
    _next_seq: int = field(default=1, init=False)
    _closed: bool = field(default=False, init=False)
    _lock: Lock = field(default_factory=Lock, init=False)

    def rejection(self, sender: str = "") -> _Rejection | None:
        """Check current admission limits without changing the mailbox."""
        with self._lock:
            return self._rejection(sender)

    def _rejection(self, sender: str) -> _Rejection | None:
        if self._closed:
            return "closed"
        if sum(key == sender for key, _ in self._pending) >= MAX_PENDING_STEERS:
            return "full"
        if self._sent[sender] >= MAX_TOTAL_STEERS_PER_TURN:
            return "limit"
        return None

    def enqueue_note(
        self,
        message: str,
        make_note: Callable[[int, str], Note],
        sender: str = "",
    ) -> tuple[int, int] | _Rejection:
        """Queue a redacted note and return its sequence and pending count, or the refusal."""
        with self._lock:
            if (rejection := self._rejection(sender)) is not None:
                return rejection
            seq = self._next_seq
            self._pending.append((sender, make_note(seq, redact_sensitive_text(message.strip()))))
            self._sent[sender] += 1
            self._next_seq += 1
            return seq, len(self._pending)

    def peek(self) -> tuple[Note, ...]:
        """Snapshot unread notes without acknowledging them."""
        with self._lock:
            return tuple(note for _, note in self._pending)

    def drain(self, count: int | None = None) -> tuple[Note, ...]:
        """Take the oldest notes, or all of them when no count is given."""
        with self._lock:
            size = len(self._pending)
            return tuple(self._pending.popleft()[1] for _ in range(size if count is None else min(count, size)))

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

    def pending_or_close(self) -> tuple[Note, ...]:
        """Snapshot unread notes, or close if there are none."""
        with self._lock:
            if self._pending:
                return tuple(note for _, note in self._pending)
            self._closed = True
            return ()

    def seal(self) -> None:
        """Stop accepting steering without discarding pending notes."""
        with self._lock:
            self._closed = True

    def close(self) -> tuple[Note, ...]:
        """Stop accepting steering and collect undelivered notes."""
        with self._lock:
            self._closed = True
            notes = tuple(note for _, note in self._pending)
            self._pending.clear()
            return notes


@dataclass(slots=True)
class SteeringChannel(SteeringMailbox[SteeringNote]):
    """A steering mailbox registered to a managed subagent and its owner."""

    subagent_id: str
    job_id: str
    child_agent_name: str
    caller_agent_name: str
    owner: dict[str, object]
    depth: int
    storage_bindings: dict[str, dict[str, object]]
    title: str
    started_by: str
    peers: Callable[[str], Iterable[SteeringChannel]]
    status_provider: Callable[[], _ChildStatus] | None = None
    model_provider: Callable[[], str | None] | None = None
    resolved_model_provider: Callable[[], str | None] | None = None
    dispatch_snapshot: SteeringDispatchSnapshot | None = field(default=None, repr=False)
    # The child's authoring facts, so a steer dispatch policy sees what the child it steers actually runs under.
    has_persona_override: bool = False
    dedicated_worker: bool = False
    has_fork: bool = False
    has_tool_override: bool = False
    session_id: str | None = None
    grant: _DelegationGrant = "delegate"
    released: asyncio.Event = field(default_factory=asyncio.Event, init=False)

    def enqueue(
        self,
        message: str,
        *,
        sender: SteeringChannel | None = None,
        approved_requested_model: str | None = None,
        approved_resolved_model: str | None = None,
        approved_destination: tuple[object, ...] | None = None,
        caller_depth: int | None = None,
    ) -> SteeringReceipt | _Rejection:
        """Queue a note with the exact model and caller-depth facts its dispatch policy checked."""
        agent, sender_id, title = (
            (sender.child_agent_name, sender.subagent_id, sender.title) if sender else (self.caller_agent_name, "", "")
        )
        if caller_depth is None:
            caller_depth = self.depth
        admitted = self.enqueue_note(
            message,
            lambda seq, text: SteeringNote(
                seq,
                text,
                agent,
                datetime.now(UTC).isoformat(),
                sender_id,
                title,
                approved_requested_model=approved_requested_model,
                approved_resolved_model=approved_resolved_model,
                approved_destination=approved_destination,
                caller_depth=caller_depth,
            ),
            sender_id,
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

    @property
    def resolved_model_name(self) -> str | None:
        """Read the child's current budget-resolved model, which can change between requests."""
        return self.resolved_model_provider() if self.resolved_model_provider is not None else None


_channels: dict[tuple[Path, str], SteeringChannel] = {}
_registry_lock = Lock()


@contextmanager
def steering_channel(
    *,
    storage_root: Path,
    subagent_id: str,
    job_id: str,
    child_agent_name: str,
    caller_agent_name: str,
    owner: ToolExecutionIdentity,
    caller_depth: int,
    storage_bindings: dict[str, dict[str, object]],
    title: str,
    peers: Callable[[str], Iterable[SteeringChannel]],
    status_provider: Callable[[], _ChildStatus] | None = None,
    model_provider: Callable[[], str | None] | None = None,
    resolved_model_provider: Callable[[], str | None] | None = None,
    dispatch_snapshot: SteeringDispatchSnapshot | None = None,
    has_persona_override: bool = False,
    dedicated_worker: bool = False,
    has_fork: bool = False,
    has_tool_override: bool = False,
    session_id: str | None = None,
    grant: _DelegationGrant = "delegate",
) -> Iterator[SteeringChannel]:
    """Expose the mailbox for precisely the lifetime of its managed child job."""
    key = (storage_root.resolve(), subagent_id)
    channel = SteeringChannel(
        subagent_id,
        job_id,
        child_agent_name,
        caller_agent_name,
        _canonical_steering_owner(owner),
        caller_depth,
        storage_bindings,
        title,
        owner.session_id.rsplit(":", 1)[-1] if caller_depth and owner.session_id else "chat",
        peers,
        status_provider,
        model_provider,
        resolved_model_provider,
        dispatch_snapshot=dispatch_snapshot,
        has_persona_override=has_persona_override,
        dedicated_worker=dedicated_worker,
        has_fork=has_fork,
        has_tool_override=has_tool_override,
        session_id=session_id,
        grant=grant,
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


def find_steering_channel(root: Path, subagent_id: str) -> SteeringChannel | None:
    """Find the channel for a known ID in a resolved storage root."""
    with _registry_lock:
        return _channels.get((root, subagent_id))


def find_owned_steering_channel(
    storage_root: Path,
    subagent_id: str,
    *,
    owner: ToolExecutionIdentity,
    caller_depth: int,
) -> SteeringChannel | tuple[str, ...] | None:
    """Resolve a full ID or unique prefix among this caller's active children only."""
    if not valid_steering_id(subagent_id):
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
    return "\n\n".join(
        (
            f"[MESSAGE from {note.caller_agent_name} {note.sender_id}, {json.dumps(note.sender_title, ensure_ascii=False)}]"
            if note.sender_id
            else f"{_PARENT_HEADER}{note.caller_agent_name}]"
        )
        + f"\n{note.message}"
        for note in notes
    )


def retained_parent_steering(messages: Sequence[Message], caller_name: str) -> tuple[str, ...]:
    """Read the original parent tasks that a paused request will replay, excluding peers and runtime notices."""
    tasks: list[str] = []
    header = f"{_PARENT_HEADER}{caller_name}]\n"
    for message in messages:
        if message.role != "user" or not message.meta.parent_steering:
            continue
        if message.meta.parent_steering_tasks is not None:
            tasks.extend(message.meta.parent_steering_tasks)
            continue
        # Older paused requests joined notes as plain text; only a single, unambiguous parent task can be recovered.
        text = message.content
        if not isinstance(text, str) or _PARENT_HEADER not in text:
            continue
        if not text.startswith(header) or "\n\n[" in text[len(header) :]:
            msg = "Cannot verify the parent steering retained by this paused delegation."
            raise ValueError(msg)
        tasks.append(text[len(header) :])
    return tuple(tasks)
