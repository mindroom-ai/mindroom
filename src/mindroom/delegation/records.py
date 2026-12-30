"""Primary-owned delegation records and their write-only workspace audit exports."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from contextlib import AbstractContextManager, contextmanager, nullcontext, suppress
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime
from functools import partial
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from weakref import WeakValueDictionary

from mindroom.agent_activity.models import now_ms
from mindroom.agent_activity.recorder import ActivityContext, record_activity
from mindroom.atomic_file import atomic_write_bytes_at, atomic_write_file_at
from mindroom.background_tasks import run_blocking_until_complete
from mindroom.constants import primary_records_dir
from mindroom.delegation.legacy_records import WorkspaceOnlyRecord, read_workspace_only_record
from mindroom.delegation.state import TERMINAL_CHILD_STATUSES
from mindroom.durable_write import create_directory_durable, write_json_file_durable
from mindroom.logging_config import get_logger
from mindroom.path_confinement import open_directory_within_root, open_regular_file_at, write_file_within_root
from mindroom.private_storage.private_instance_identity_store import has_matching_private_instance_owner
from mindroom.private_storage.workspace_reservations import reserve_workspace_for_setup, workspace_export
from mindroom.redaction import redact_sensitive_data
from mindroom.runtime_resolution import record_private_instance_owner, resolve_agent_storage
from mindroom.tool_system.output_files import current_tool_workdir
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    parse_tool_execution_identity_payload,
    serialize_tool_execution_identity,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.delegation.state import DelegationTerminalStatus, SubagentPersona

__all__ = [
    "DelegationEvent",
    "DelegationMetadata",
    "DelegationRecordHandle",
    "DelegationRecordLimitError",
    "DelegationRecordLocator",
    "DelegationRecordOwner",
]

logger = get_logger(__name__)

type _DelegationActiveStatus = Literal["running", "paused"]
type _DelegationEventKind = Literal[
    "delegation_started",
    "delegation_finished",
    "output",
    "tool_call",
    "tool_result",
    "approval_requested",
    "approval_decision",
    "parent_steering",
    "peer_message",
    "error",
    "status",
    "usage",
]
type _JsonValue = None | bool | int | float | str | list["_JsonValue"] | dict[str, "_JsonValue"]

_SCHEMA_VERSION = 1
_DELEGATION_DIRECTORY = Path(".mindroom/delegations")
_RECEIPT_DIRECTORY = Path(".mindroom/delegation_receipts")
_EVENT_LOG = "events.jsonl"
_STATE_FILE = "state.json"
_MAX_INLINE_VALUE_BYTES = 64 * 1024
# Caps on what one record may hold; values above _MAX_INLINE_VALUE_BYTES move to artifacts/.
_MAX_RUN_BYTES = 4 << 20
_MAX_EVENT_LINE_BYTES = 1 << 20
_MAX_EVENT_LOG_BYTES = 64 << 20
_MAX_EVENTS = 65536
# Other events stop this far short of the log cap, so the terminal event, four inline values at most, always fits.
_FINISH_EVENT_HEADROOM_BYTES = 1 << 20
# A new run.json keeps room for the three inline values and timestamps finish adds.
_FINISH_RUN_HEADROOM_BYTES = 3 * _MAX_INLINE_VALUE_BYTES + 256
# The state snapshot, run.json, and the receipt catch up on each status change, every this many events, and each time
# the event log grows past a multiple of this many bytes, which bounds the log a load replays past the snapshot.
_REFRESH_EVERY_EVENTS = 32
_REFRESH_EVERY_BYTES = 256 << 10
_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
# Writers of one record exclude each other in this process, without a lock file worker code could hold.
_RECORD_LOCKS: WeakValueDictionary[Path, threading.Lock] = WeakValueDictionary()
_RECORD_LOCKS_GUARD = threading.Lock()


class DelegationRecordLimitError(ValueError):
    """An event the record's size limits refuse before anything is written."""


@dataclass(frozen=True)
class DelegationMetadata:
    """Stable identities and source context for one delegated run."""

    caller_agent_name: str
    child_agent_name: str
    requester_id: str | None
    parent_run_id: str | None
    parent_tool_call_id: str | None
    source_room_id: str | None
    source_thread_id: str | None
    model_name: str | None
    task: str
    subagent_id: str
    parent_delegation_id: str | None = None
    previous_delegation_id: str | None = None
    persona: SubagentPersona | None = None


@dataclass(frozen=True)
class DelegationRecordLocator:
    """Persistable identity used to reopen one scoped record after restart."""

    delegation_id: str
    started_date: str
    caller_agent_name: str
    child_agent_name: str
    caller_execution_identity: ToolExecutionIdentity | None
    child_execution_identity: ToolExecutionIdentity | None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe locator without persisting trusted filesystem paths."""
        return {
            "delegation_id": self.delegation_id,
            "started_date": self.started_date,
            "caller_agent_name": self.caller_agent_name,
            "child_agent_name": self.child_agent_name,
            "caller_execution_identity": (
                serialize_tool_execution_identity(self.caller_execution_identity)
                if self.caller_execution_identity is not None
                else None
            ),
            "child_execution_identity": (
                serialize_tool_execution_identity(self.child_execution_identity)
                if self.child_execution_identity is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, payload: object) -> DelegationRecordLocator:
        """Parse one persisted locator and reject path-like or malformed identities."""
        if not isinstance(payload, dict):
            msg = "Delegation record locator must be an object"
            raise TypeError(msg)
        raw = cast("dict[str, object]", payload)
        expected_fields = {
            "delegation_id",
            "started_date",
            "caller_agent_name",
            "child_agent_name",
            "caller_execution_identity",
            "child_execution_identity",
        }
        if raw.keys() != expected_fields:
            msg = "Delegation record locator has unexpected fields"
            raise ValueError(msg)
        delegation_id = _validated_id(raw["delegation_id"])
        started_date = _validated_date(raw["started_date"])
        caller_agent_name = _required_string(raw["caller_agent_name"], field_name="caller_agent_name")
        child_agent_name = _required_string(raw["child_agent_name"], field_name="child_agent_name")
        return cls(
            delegation_id=delegation_id,
            started_date=started_date,
            caller_agent_name=caller_agent_name,
            child_agent_name=child_agent_name,
            caller_execution_identity=_parse_optional_execution_identity(
                raw["caller_execution_identity"],
                field_name="caller_execution_identity",
            ),
            child_execution_identity=_parse_optional_execution_identity(
                raw["child_execution_identity"],
                field_name="child_execution_identity",
            ),
        )


@dataclass(frozen=True)
class DelegationRecordHandle:
    """Resolved paths plus the restart-safe identity for one delegation record."""

    locator: DelegationRecordLocator
    scoped_path: str
    child_workspace: Path
    caller_workspace: Path
    # The primary-only directory holding the record's working state, of which the workspace files are exports.
    state_dir: Path
    private_user_scope: tuple[Path, str, str] | None

    @property
    def _record_reference(self) -> str:
        """Return a stable agent-scoped reference suitable for caller output."""
        return f"{self.locator.child_agent_name}:{self.scoped_path}"

    def to_receipt(self) -> str:
        """Render a concise caller-visible record reference.

        Beside a workdir the caller's tools resolve relative paths there, so the record is named by its absolute path in
        the child's workspace.
        """
        reference = (
            self._record_reference if current_tool_workdir() is None else str(self.child_workspace / self.scoped_path)
        )
        return f"Delegation {self.locator.delegation_id} record: {reference}"


@dataclass(frozen=True)
class DelegationEvent:
    """One ordered event appended while delegated work progresses."""

    kind: _DelegationEventKind
    data: Mapping[str, object] = field(default_factory=dict)
    timestamp: str | None = None
    status: _DelegationActiveStatus | None = None
    event_id: str | None = None


@dataclass
class _RecordState:
    """One record's committed state; state.json holds a snapshot of it that the event log beside it extends."""

    # The run.json document the workspace receives.
    run: dict[str, Any]
    log_bytes: int = 0
    event_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DelegationRecordOwner:
    """Resolve scoped workspaces, own each record's state, and export it to the workspaces."""

    config: Config
    runtime_paths: RuntimePaths

    async def start(
        self,
        metadata: DelegationMetadata,
        *,
        caller_execution_identity: ToolExecutionIdentity | None,
        child_execution_identity: ToolExecutionIdentity | None,
        delegation_id: str,
    ) -> DelegationRecordHandle:
        """Create an initial record and caller-scoped receipt before child execution."""
        started = now_ms()
        handle = await run_blocking_until_complete(
            partial(
                self._start,
                metadata,
                caller_execution_identity=caller_execution_identity,
                child_execution_identity=child_execution_identity,
                delegation_id=delegation_id,
            ),
        )

        self._activity(handle.locator, "running", started)
        return handle

    def _activity(self, locator: DelegationRecordLocator, status: str, started: int) -> None:
        child, caller = locator.child_execution_identity, locator.caller_execution_identity
        if child is None:
            return
        record_activity(
            self.config,
            self.runtime_paths,
            ActivityContext(
                locator.child_agent_name,
                child.requester_id,
                child.room_id,
                child.resolved_thread_id,
                related_agents=(locator.caller_agent_name, child.recipient, *((caller.recipient,) if caller else ())),
            ),
            "delegation",
            (locator.delegation_id,),
            "running" if status == "running" else "completed" if status == "completed" else "failed",
            "Delegated agent run",
            timestamp_ms=started,
            raw_status=status,
        )

    async def reopen(self, locator: DelegationRecordLocator) -> DelegationRecordHandle:
        """Re-resolve and validate one record from its persisted identity."""
        return await run_blocking_until_complete(self._reopen, locator)

    async def highest_event_index(self, handle: DelegationRecordHandle, prefix: str) -> int:
        """Return the largest integer a committed event id carries after ``prefix``, or 0 when none does."""
        return await run_blocking_until_complete(self._highest_event_index, handle, prefix)

    async def append_event(
        self,
        handle: DelegationRecordHandle,
        event: DelegationEvent,
    ) -> None:
        """Append one full, redacted event and refresh the record's exports."""
        await run_blocking_until_complete(self._append_snapshot_prefix, handle, (event,), 0)

    async def reconcile_snapshot(self, handle: DelegationRecordHandle, events: Sequence[DelegationEvent]) -> None:
        """Replay an ordered snapshot, sharing the first successful repair across consecutive ordinary duplicates."""
        index = 0
        while index < len(events):
            # Cancellation drains only the current operation, never a later new event in the snapshot.
            index = await run_blocking_until_complete(self._append_snapshot_prefix, handle, events, index)

    async def finish(
        self,
        handle: DelegationRecordHandle,
        *,
        status: DelegationTerminalStatus,
        output: object | None = None,
        error: object | None = None,
        usage: object | None = None,
    ) -> None:
        """Settle one record; a record that is already settled keeps its first outcome."""
        outcome = await run_blocking_until_complete(
            partial(
                self._finish,
                handle,
                status=status,
                output=output,
                error=error,
                usage=usage,
            ),
        )

        if outcome is not None:
            started, stored_status = outcome
            try:
                started_ms = int(datetime.fromisoformat(started).timestamp() * 1000)
            except (TypeError, ValueError):
                started_ms = now_ms()
            self._activity(handle.locator, stored_status, started_ms)

    def _start(
        self,
        metadata: DelegationMetadata,
        *,
        caller_execution_identity: ToolExecutionIdentity | None,
        child_execution_identity: ToolExecutionIdentity | None,
        delegation_id: str,
    ) -> DelegationRecordHandle:
        _validate_metadata(metadata)
        resolved_id = _validated_id(delegation_id)
        timestamp = _utc_timestamp()
        locator = DelegationRecordLocator(
            delegation_id=resolved_id,
            started_date=timestamp[:10],
            caller_agent_name=metadata.caller_agent_name,
            child_agent_name=metadata.child_agent_name,
            caller_execution_identity=caller_execution_identity,
            child_execution_identity=child_execution_identity,
        )
        handle = self._resolve_handle(locator)
        run = redact_sensitive_data(
            {
                "schema_version": _SCHEMA_VERSION,
                "delegation_id": resolved_id,
                **asdict(metadata),
                "persona": _persona_record(metadata.persona),
                "status": "running",
                "started_at": timestamp,
                "updated_at": timestamp,
                "finished_at": None,
                "output": None,
                "error": None,
                "usage": None,
                "event_count": 0,
                "record_reference": handle._record_reference,
            },
        )
        state = _RecordState(cast("dict[str, Any]", run))
        if len(_json_bytes(state.run)) + _FINISH_RUN_HEADROOM_BYTES > _MAX_RUN_BYTES:
            msg = "Delegation record exceeds its size limit"
            raise DelegationRecordLimitError(msg)
        with _record_lock(handle):
            if (handle.state_dir / _STATE_FILE).exists():
                msg = f"Delegation record already exists: {resolved_id}"
                raise FileExistsError(msg)
            child = resolve_agent_storage(
                metadata.child_agent_name,
                self.config,
                self.runtime_paths,
                execution_identity=child_execution_identity,
            )
            owner = record_private_instance_owner(metadata.child_agent_name, child.execution, self.runtime_paths)
            if owner is not None and handle.private_user_scope is not None:
                # Once this event commits, export can create the workspace even if first setup fails.
                reserve_workspace_for_setup(self.runtime_paths.storage_root, handle.child_workspace)
            create_directory_durable(handle.state_dir, mode=0o700)
            line = _commit_event(
                handle,
                state,
                _event_payload(
                    sequence=1,
                    timestamp=timestamp,
                    kind="delegation_started",
                    data={},
                    status="running",
                    event_id="delegation_started",
                ),
            )
            _write_state(handle, state)
            _write_exports(handle, state, line)
        return handle

    def _reopen(self, locator: DelegationRecordLocator) -> DelegationRecordHandle:
        handle = self._resolve_handle(locator)
        with _record_lock(handle):
            _load_state(handle)
        return handle

    def _highest_event_index(self, handle: DelegationRecordHandle, prefix: str) -> int:
        handle = self._validated_handle(handle)
        with _record_lock(handle):
            state = _load_state(handle)
            if isinstance(state, WorkspaceOnlyRecord):
                return 0
            indexes = (_event_index(json.loads(line)["event_id"], prefix) for line in _committed_lines(handle, state))
            return max(indexes, default=0)

    def _append_snapshot_prefix(
        self,
        handle: DelegationRecordHandle,
        events: Sequence[DelegationEvent],
        index: int,
    ) -> int:
        handle = self._validated_handle(handle)
        with _record_lock(handle):
            state = _load_state(handle)
            event = events[index]
            index += 1
            if isinstance(state, WorkspaceOnlyRecord):
                return index
            if event.event_id is not None and _event_id_digest(event.event_id) in state.event_ids:
                _sync_log(handle)
                # A replay repairs the event export a crash may have left short, and a replayed status change the views.
                exported = _write_exports(handle, state, refresh=event.status is not None)
                if exported and event.status is None and index < len(events):
                    # The log is synced and the export repaired for these committed events under the same lock.
                    index = _skip_snapshot_duplicates(events, index, set(state.event_ids))
                return index
            _ensure_active(state.run)
            sequence = state.run["event_count"] + 1
            data, artifacts = _redacted_event_data(sequence=sequence, data=event.data)
            payload = _event_payload(
                sequence=sequence,
                timestamp=event.timestamp or _utc_timestamp(),
                kind=event.kind,
                data=data,
                status=event.status,
                event_id=event.event_id,
            )
            line = _commit_event(handle, state, payload)
            refresh = (
                event.status is not None
                or sequence % _REFRESH_EVERY_EVENTS == 0
                or (state.log_bytes - len(line)) // _REFRESH_EVERY_BYTES != state.log_bytes // _REFRESH_EVERY_BYTES
            )
            # The exports go first: an artifact exists only in them, and a failed snapshot leaves the event committed.
            _write_exports(handle, state, line, artifacts, refresh=refresh)
            if refresh:
                _write_state(handle, state)
            return index

    def _finish(
        self,
        handle: DelegationRecordHandle,
        *,
        status: DelegationTerminalStatus,
        output: object | None,
        error: object | None,
        usage: object | None,
    ) -> tuple[str, str] | None:
        if status not in TERMINAL_CHILD_STATUSES:
            msg = f"Invalid delegation terminal status: {status}"
            raise ValueError(msg)
        handle = self._validated_handle(handle)
        with _record_lock(handle):
            state = _load_state(handle)
            if isinstance(state, WorkspaceOnlyRecord):
                return None
            line = b""
            artifacts: dict[str, bytes] = {}
            # The first terminal outcome stands, so a later finish, even with another status, only refreshes exports.
            if state.run["status"] not in TERMINAL_CHILD_STATUSES:
                sequence = state.run["event_count"] + 1
                terminal_data, artifacts = _redacted_event_data(
                    sequence=sequence,
                    data={"status": status, "output": output, "error": error, "usage": usage},
                )
                payload = _event_payload(
                    sequence=sequence,
                    timestamp=_utc_timestamp(),
                    kind="delegation_finished",
                    data=terminal_data,
                    status=None,
                    event_id="delegation_finished",
                )
                line = _commit_event(handle, state, payload, terminal=True)
            else:
                _sync_log(handle)
            # Every finish, a replayed one included, rewrites the exports and renders transcript.md.
            _write_exports(handle, state, line, artifacts, final=True)
            if line:
                _write_state(handle, state)
            return str(state.run["started_at"]), str(state.run["status"])

    def _resolve_handle(self, locator: DelegationRecordLocator) -> DelegationRecordHandle:
        delegation_id = _validated_id(locator.delegation_id)
        started_date = _validated_date(locator.started_date)
        child = resolve_agent_storage(
            locator.child_agent_name,
            self.config,
            self.runtime_paths,
            execution_identity=locator.child_execution_identity,
        )
        caller = resolve_agent_storage(
            locator.caller_agent_name,
            self.config,
            self.runtime_paths,
            execution_identity=locator.caller_execution_identity,
        )
        execution = child.execution
        identity = execution.execution_identity
        private_user_scope = (
            (self.runtime_paths.storage_root, execution.worker_key, identity.requester_id)
            if execution.policy.private_workspace_enabled
            and execution.execution_scope == "user"
            and execution.worker_key is not None
            and identity is not None
            and identity.requester_id is not None
            else None
        )
        # Lookup only resolves paths, including when cancellation uses a retained storage configuration.
        return DelegationRecordHandle(
            locator=locator,
            scoped_path=(_DELEGATION_DIRECTORY / started_date / delegation_id).as_posix(),
            child_workspace=child.workspace(self.config, self.runtime_paths).root,
            caller_workspace=caller.workspace(self.config, self.runtime_paths).root,
            state_dir=primary_records_dir(child.state_root, self.runtime_paths)
            / "delegations"
            / started_date
            / delegation_id,
            private_user_scope=private_user_scope,
        )

    def _validated_handle(self, handle: DelegationRecordHandle) -> DelegationRecordHandle:
        resolved = self._resolve_handle(handle.locator)
        if resolved != handle:
            msg = f"Delegation record handle path mismatch: {handle.locator.delegation_id}"
            raise ValueError(msg)
        return resolved


def _required_string(value: object, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        msg = f"Delegation {field_name} must be a non-empty string"
        raise ValueError(msg)
    return value


def _validated_id(value: object) -> str:
    delegation_id = _required_string(value, field_name="delegation_id")
    if _ID_PATTERN.fullmatch(delegation_id) is None:
        msg = "Delegation delegation_id must contain only letters, numbers, underscores, or hyphens"
        raise ValueError(msg)
    return delegation_id


def _validated_date(value: object) -> str:
    started_date = _required_string(value, field_name="started_date")
    try:
        parsed = date.fromisoformat(started_date)
    except ValueError as exc:
        msg = "Delegation started_date must be an ISO date"
        raise ValueError(msg) from exc
    if parsed.isoformat() != started_date:
        msg = "Delegation started_date must be a canonical ISO date"
        raise ValueError(msg)
    return started_date


def _parse_optional_execution_identity(
    payload: object,
    *,
    field_name: str,
) -> ToolExecutionIdentity | None:
    if payload is None:
        return None
    return parse_tool_execution_identity_payload(payload, error_prefix=f"Delegation locator {field_name}")


def _validate_metadata(metadata: DelegationMetadata) -> None:
    _required_string(metadata.caller_agent_name, field_name="caller_agent_name")
    _required_string(metadata.child_agent_name, field_name="child_agent_name")
    _required_string(metadata.task, field_name="task")


def _utc_timestamp() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _receipt_relative_path(locator: DelegationRecordLocator) -> Path:
    return _RECEIPT_DIRECTORY / _validated_date(locator.started_date) / f"{_validated_id(locator.delegation_id)}.json"


@contextmanager
def _record_lock(handle: DelegationRecordHandle) -> Iterator[None]:
    """Serialize the writers of one record without taking a lock worker code could hold."""
    with _RECORD_LOCKS_GUARD:
        lock = _RECORD_LOCKS.get(handle.state_dir)
        if lock is None:
            lock = threading.Lock()
            _RECORD_LOCKS[handle.state_dir] = lock
    with lock:
        yield


def _load_state(handle: DelegationRecordHandle) -> _RecordState | WorkspaceOnlyRecord:
    """Return the record's committed state, or the marker of a record that predates primary-owned state.

    The event log is the commit point: the state snapshot plus each whole event logged after it.
    """
    try:
        payload = (handle.state_dir / _STATE_FILE).read_bytes()
    except FileNotFoundError:
        return read_workspace_only_record(handle.child_workspace, handle.scoped_path)
    state = _RecordState(**json.loads(payload))
    with (handle.state_dir / _EVENT_LOG).open("rb") as log:
        log.seek(state.log_bytes)
        for line in log:
            # A torn or garbled tail never counts, and the next append truncates it.
            try:
                event = json.loads(line) if line.endswith(b"\n") else None
            except ValueError:
                event = None
            if not isinstance(event, dict) or event.get("sequence") != state.run["event_count"] + 1:
                break
            _fold_event(state, event, len(line))
    return state


def _event_id_digest(event_id: str) -> str:
    # Fixed-size digests keep long event IDs from growing the state file.
    return hashlib.blake2b(event_id.encode("utf-8", "surrogatepass"), digest_size=16).hexdigest()


def _skip_snapshot_duplicates(events: Sequence[DelegationEvent], index: int, committed_ids: set[str]) -> int:
    """Stop before a new event or status refresh, which needs its own durable operation."""
    while index < len(events):
        event = events[index]
        if event.status is not None or event.event_id is None or _event_id_digest(event.event_id) not in committed_ids:
            break
        index += 1
    return index


def _event_index(event_id: object, prefix: str) -> int:
    """Return the integer ``event_id`` carries after ``prefix``, or 0 for an id of another shape."""
    if not isinstance(event_id, str) or not event_id.startswith(prefix):
        return 0
    suffix = event_id[len(prefix) :]
    return int(suffix) if suffix.isascii() and suffix.isdigit() else 0


@contextmanager
def _record_directory(handle: DelegationRecordHandle) -> Iterator[int]:
    """Pin the workspace record directory by a no-follow walk from the child workspace, creating what is missing."""
    workspace: AbstractContextManager[Path | int]
    if handle.private_user_scope is None:
        handle.child_workspace.mkdir(parents=True, exist_ok=True)
        workspace = nullcontext(handle.child_workspace)
    else:
        base, worker_key, requester_id = handle.private_user_scope
        workspace = workspace_export(
            base,
            handle.child_workspace,
            partial(has_matching_private_instance_owner, base, worker_key, requester_id),
        )
    with workspace as root, open_directory_within_root(root, handle.scoped_path, create=True, mode=0o700) as record_fd:
        yield record_fd


def _json_bytes(payload: object) -> bytes:
    return (json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")


def _write_all(descriptor: int, payload: bytes) -> None:
    remaining = memoryview(payload)
    while remaining:
        remaining = remaining[os.write(descriptor, remaining) :]


def _commit_event(
    handle: DelegationRecordHandle,
    state: _RecordState,
    payload: Mapping[str, Any],
    *,
    terminal: bool = False,
) -> bytes:
    """Commit one event by a durable append to the primary log, count it in the state, and return its line."""
    line = (json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    log_limit = _MAX_EVENT_LOG_BYTES if terminal else _MAX_EVENT_LOG_BYTES - _FINISH_EVENT_HEADROOM_BYTES
    event_limit = _MAX_EVENTS if terminal else _MAX_EVENTS - 1
    if (
        len(line) > _MAX_EVENT_LINE_BYTES
        or state.log_bytes + len(line) > log_limit
        or state.run["event_count"] >= event_limit
    ):
        msg = "Delegation event exceeds its size limit"
        raise DelegationRecordLimitError(msg)
    descriptor = os.open(handle.state_dir / _EVENT_LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC, 0o600)
    try:
        # Bytes past the committed events, a torn or failed append, are dropped first.
        os.ftruncate(descriptor, state.log_bytes)
        try:
            _write_all(descriptor, line)
            os.fsync(descriptor)
        except BaseException:
            # An append that failed must not count when the record is next loaded, after a power loss either.
            with suppress(OSError):
                os.ftruncate(descriptor, state.log_bytes)
                os.fsync(descriptor)
            raise
    finally:
        os.close(descriptor)
    _fold_event(state, payload, len(line))
    return line


def _sync_log(handle: DelegationRecordHandle) -> None:
    """Flush the primary log before acknowledging an event it already holds, which a crashed writer may not have."""
    descriptor = os.open(handle.state_dir / _EVENT_LOG, os.O_WRONLY | os.O_APPEND | os.O_CLOEXEC)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_state(handle: DelegationRecordHandle, state: _RecordState) -> None:
    """Snapshot the state, so a load replays only the events logged after it."""
    write_json_file_durable(handle.state_dir / _STATE_FILE, asdict(state), strict_atomic_replace=True)


def _fold_event(state: _RecordState, event: Mapping[str, Any], line_bytes: int) -> None:
    """Fold one committed event of ``line_bytes`` log bytes into the state and its run view."""
    run = state.run
    run["event_count"] = event["sequence"]
    run["updated_at"] = event["timestamp"]
    if event["status"] is not None:
        run["status"] = event["status"]
    if event["kind"] == "delegation_finished":
        terminal_data = event["data"]
        run["status"] = terminal_data["status"]
        run["finished_at"] = event["timestamp"]
        run["output"] = terminal_data["output"]
        run["error"] = terminal_data["error"]
        run["usage"] = terminal_data["usage"]
    state.log_bytes += line_bytes
    if event["event_id"] is not None:
        state.event_ids.append(_event_id_digest(event["event_id"]))


def _ensure_active(run: Mapping[str, Any]) -> None:
    if run["status"] in TERMINAL_CHILD_STATUSES:
        msg = f"Delegation record is already terminal: {run['delegation_id']}"
        raise ValueError(msg)


def _event_payload(
    *,
    sequence: int,
    timestamp: str,
    kind: _DelegationEventKind,
    data: Mapping[str, object],
    status: _DelegationActiveStatus | None,
    event_id: str | None,
) -> dict[str, object]:
    return {
        "schema_version": _SCHEMA_VERSION,
        "sequence": sequence,
        "timestamp": timestamp,
        "kind": kind,
        "data": data,
        "status": status,
        "event_id": event_id,
    }


def _write_exports(
    handle: DelegationRecordHandle,
    state: _RecordState,
    line: bytes = b"",
    artifacts: Mapping[str, bytes] | None = None,
    *,
    final: bool = False,
    refresh: bool = True,
) -> bool:
    """Write the workspace exports and the caller's receipt from the committed state, never reading them back.

    The event export is appended for each event; run.json and the receipt are rewritten only with ``refresh``.
    Worker code can replace these files or their directories at will, so a failed write is only logged.
    """
    exported = True
    try:
        with _record_directory(handle) as record_fd:
            if artifacts:
                with open_directory_within_root(record_fd, "artifacts", create=True, mode=0o700) as artifacts_fd:
                    for artifact_name, encoded in artifacts.items():
                        atomic_write_bytes_at(artifacts_fd, artifact_name, encoded)
            if refresh:
                atomic_write_bytes_at(record_fd, "run.json", _json_bytes(state.run))
            if final or not _append_export(record_fd, line, size_before=state.log_bytes - len(line)):
                with atomic_write_file_at(record_fd, _EVENT_LOG) as export:
                    export.writelines(_committed_lines(handle, state))
            if final:
                _write_transcript(handle, record_fd, state)
    except (OSError, ValueError) as exc:
        logger.warning("delegation_record_export_failed", delegation_id=handle.locator.delegation_id, error=str(exc))
        exported = False
    if refresh:
        try:
            _write_receipt(handle, state.run)
        except (OSError, ValueError) as exc:
            logger.warning(
                "delegation_receipt_export_failed",
                delegation_id=handle.locator.delegation_id,
                error=str(exc),
            )
            return False
    return exported


def _append_export(record_fd: int, line: bytes, *, size_before: int) -> bool:
    """Append the newest event to the workspace log while its size still matches the events committed before it."""
    try:
        descriptor = open_regular_file_at(record_fd, _EVENT_LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    except (OSError, ValueError):
        # A link, FIFO, hard link, or unwritable file at the name is replaced by a rewrite instead.
        return False
    try:
        if os.fstat(descriptor).st_size != size_before:
            return False
        _write_all(descriptor, line)
    finally:
        os.close(descriptor)
    return True


def _committed_lines(handle: DelegationRecordHandle, state: _RecordState) -> Iterator[bytes]:
    """Yield the primary log's committed events in order, one line each."""
    with (handle.state_dir / _EVENT_LOG).open("rb") as log:
        yield from islice(log, state.run["event_count"])


def _redacted_event_data(
    *,
    sequence: int,
    data: Mapping[str, object],
) -> tuple[dict[str, _JsonValue], dict[str, bytes]]:
    """Return the event's redacted data and the oversized values it references, which export as artifacts."""
    redacted = redact_sensitive_data(data)
    if not isinstance(redacted, dict):
        return {"value": cast("_JsonValue", redacted)}, {}
    materialized: dict[str, _JsonValue] = {}
    artifacts: dict[str, bytes] = {}
    for index, (field_name, value) in enumerate(redacted.items(), start=1):
        encoded = json.dumps(value, sort_keys=True).encode("utf-8")
        if len(encoded) <= _MAX_INLINE_VALUE_BYTES:
            materialized[field_name] = value
            continue
        artifact_name = f"{sequence:06d}-{index:02d}-{_safe_artifact_label(field_name)}.json"
        artifact_relative_path = Path("artifacts") / artifact_name
        artifacts[artifact_name] = encoded
        materialized[field_name] = {
            "artifact_path": artifact_relative_path.as_posix(),
            "byte_count": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "oversized": True,
            "redacted": True,
        }
    return materialized, artifacts


def _safe_artifact_label(value: str) -> str:
    label = re.sub(r"[^A-Za-z0-9_-]+", "-", value).strip("-")
    return (label or "value")[:64]


def _write_receipt(
    handle: DelegationRecordHandle,
    run: Mapping[str, Any],
) -> None:
    receipt = {
        "schema_version": _SCHEMA_VERSION,
        "delegation_id": handle.locator.delegation_id,
        "caller_agent_name": handle.locator.caller_agent_name,
        "child_agent_name": handle.locator.child_agent_name,
        "subagent_id": run["subagent_id"],
        "status": run["status"],
        "record_reference": handle._record_reference,
        "started_at": run["started_at"],
        "updated_at": run["updated_at"],
        "finished_at": run["finished_at"],
    }
    write_file_within_root(
        handle.caller_workspace,
        _receipt_relative_path(handle.locator),
        _json_bytes(redact_sensitive_data(receipt)),
        dir_mode=0o700,
    )


def _persona_record(persona: SubagentPersona | None) -> dict[str, object] | None:
    """Describe an authored child's persona; the digest identifies the exact prompt the child received."""
    if persona is None:
        return None
    return {**asdict(persona), "system_prompt_sha256": hashlib.sha256(persona.system_prompt.encode()).hexdigest()}


def _write_transcript(
    handle: DelegationRecordHandle,
    record_fd: int,
    state: _RecordState,
) -> None:
    run = state.run
    header = [
        f"# Delegation {run['delegation_id']}",
        "",
        f"- Caller: {run['caller_agent_name']}",
        f"- Child: {run['child_agent_name']}",
        f"- Model: {run['model_name']}",
        f"- Status: {run['status']}",
        f"- Started: {run['started_at']}",
        f"- Updated: {run['updated_at']}",
        f"- Record: {run['record_reference']}",
        "",
        "## Task",
        "",
        run["task"],
        "",
        *(["## System prompt", "", run["persona"]["system_prompt"], ""] if run.get("persona") else []),
        "## Events",
        "",
        "",
    ]
    with atomic_write_file_at(record_fd, "transcript.md") as transcript:
        transcript.write("\n".join(header).encode("utf-8"))
        for index, line in enumerate(_committed_lines(handle, state)):
            event = json.loads(line)
            section = [
                f"### {event['sequence']}. {event['kind']}",
                "",
                f"Timestamp: {event['timestamp']}",
                "",
                "```json",
                json.dumps(event["data"], ensure_ascii=False, separators=(",", ":"), sort_keys=True),
                "```",
                "",
            ]
            separator = "\n" if index else ""
            transcript.write((separator + "\n".join(section)).encode("utf-8"))
