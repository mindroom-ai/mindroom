"""Internal durable storage for private runtime identities."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, NoReturn, cast

from mindroom.durable_write import create_directory_durable, write_json_file_durable
from mindroom.file_locks import advisory_file_lock
from mindroom.json_utils import DuplicateJSONKeyError, object_with_unique_keys
from mindroom.path_confinement import OS_NOISE_ENTRY_NAMES
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    WorkerScope,
    agent_state_root_path,
    private_instance_scope_root_path,
    private_instances_root_path,
    resolve_worker_key,
    shared_storage_root,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

__all__ = [
    "PrivateInstance",
    "PrivateInstanceIdentity",
    "PrivateInstanceIdentityError",
    "PrivateInstanceListing",
    "ensure_private_instance_identity",
    "is_recorded_private_instance",
    "load_private_instance_identity",
    "load_private_instance_record_payload",
    "parse_private_instance_identity_payload",
    "private_instances_for_agent",
    "reconstruct_private_instance_worker_key",
    "scan_private_instances_for_agent",
]

_RECORD_FILENAME: Final = ".mindroom-private-instance.json"
_LOCK_FILENAME: Final = ".mindroom-private-instance.lock"
_RECORD_FORMAT: Final = "mindroom-private-instance"
_RECORD_VERSION: Final = 1
_RECORD_FIELDS: Final = frozenset({"format", "version", "worker_key", "requester_id"})


@dataclass(frozen=True)
class PrivateInstanceIdentity:
    """The requester and worker key that authoritatively own one private scope."""

    worker_key: str
    requester_id: str


class PrivateInstanceIdentityError(ValueError):
    """Raised when a private-instance identity record is invalid or conflicting."""


@dataclass(frozen=True)
class PrivateInstance:
    """One private-instance root on disk and the requester the primary recorded when it materialized the scope.

    ``requester_id`` is ``None`` when the primary's copy of the scope record is missing,
    unreadable, invalid, or belongs to a different worker scope than the agent runs under
    today; sandbox runner code can write a record into the scope itself, but not that copy.
    """

    state_root: Path
    requester_id: str | None


@dataclass(frozen=True)
class PrivateInstanceListing:
    """Private instances found by a scan, with I/O failures that require a retry."""

    instances: tuple[PrivateInstance, ...]
    directory_errors: tuple[OSError, ...] = ()
    owner_errors: tuple[PrivateInstanceIdentityError | OSError, ...] = ()

    @property
    def errors(self) -> tuple[Exception, ...]:
        """Return all failures that require retrying requester discovery."""
        return self.directory_errors + self.owner_errors

    @property
    def complete(self) -> bool:
        """Return whether the scan finished without an I/O failure."""
        return not self.errors


def private_instances_for_agent(
    base_storage_path: Path,
    agent_name: str,
    worker_scope: WorkerScope,
) -> tuple[PrivateInstance, ...]:
    """Return the private-instance roots, sorted by path, or raise if directory traversal was incomplete."""
    listing = scan_private_instances_for_agent(base_storage_path, agent_name, worker_scope)
    if listing.directory_errors:
        raise listing.directory_errors[0]
    return listing.instances


def scan_private_instances_for_agent(
    base_storage_path: Path,
    agent_name: str,
    worker_scope: WorkerScope,
    *,
    on_scope_error: Callable[[Path | None, OSError], None] | None = None,
) -> PrivateInstanceListing:
    """Keep verified siblings and report I/O errors by candidate state root, or None for a namespace failure."""
    try:
        trusted_base_path = shared_storage_root(base_storage_path)
        instances_root = private_instances_root_path(trusted_base_path)
        if not _is_real_directory(instances_root):
            return PrivateInstanceListing(())
        scope_roots = tuple(instances_root.iterdir())
        names = {agent_name, agent_state_root_path(trusted_base_path, agent_name).name}
    except (FileNotFoundError, NotADirectoryError):
        return PrivateInstanceListing(())
    except OSError as exc:
        _notify_scope_error(on_scope_error, None, exc)
        return PrivateInstanceListing((), directory_errors=(exc,))

    instances: list[PrivateInstance] = []
    directory_errors: list[OSError] = []
    owner_errors: list[PrivateInstanceIdentityError | OSError] = []
    for scope_root in scope_roots:
        if scope_root.name in OS_NOISE_ENTRY_NAMES:
            continue
        for state_root in _instance_state_roots(scope_root, names):
            if isinstance(state_root, OSError):
                directory_errors.append(state_root)
                _notify_scope_error(on_scope_error, scope_root / agent_name, state_root)
                continue
            try:
                requester_id = _instance_requester(trusted_base_path, scope_root, worker_scope)
            except (PrivateInstanceIdentityError, OSError) as exc:
                if _is_record_io_error(exc):
                    owner_errors.append(exc)
                    _notify_scope_error(on_scope_error, scope_root / agent_name, exc)
                requester_id = None
            instances.append(PrivateInstance(state_root, requester_id))
    return PrivateInstanceListing(
        tuple(sorted(instances, key=lambda instance: instance.state_root)),
        directory_errors=tuple(directory_errors),
        owner_errors=tuple(owner_errors),
    )


def _notify_scope_error(
    callback: Callable[[Path | None, OSError], None] | None,
    state_root: Path | None,
    error: PrivateInstanceIdentityError | OSError,
) -> None:
    cause = error.__cause__ if isinstance(error, PrivateInstanceIdentityError) else error
    if (
        callback is not None
        and isinstance(cause, OSError)
        and not isinstance(cause, FileNotFoundError | NotADirectoryError)
    ):
        callback(state_root, cause)


def _instance_state_roots(scope_root: Path, names: set[str]) -> Iterator[Path | OSError]:
    try:
        if not _is_real_directory(scope_root):
            return
        for path in scope_root.iterdir():
            if path.name not in names:
                continue
            try:
                if _is_real_directory(path):
                    yield path
            except OSError as exc:
                yield exc
    except OSError as exc:
        yield exc


def _is_real_directory(path: Path) -> bool:
    # Unlike Path.is_dir() on Python 3.14, lstat preserves I/O failures and does not follow symlinks.
    return stat.S_ISDIR(path.lstat().st_mode)


def _instance_requester(trusted_base_path: Path, scope_root: Path, worker_scope: WorkerScope) -> str | None:
    """Report an owner only when the primary's record verifies it for this worker scope."""
    identity = _load_identity(trusted_base_path, scope_root, _primary_record_path(trusted_base_path, scope_root))
    if identity is None or _worker_key_scope(identity.worker_key) != worker_scope:
        return None
    return identity.requester_id


def is_recorded_private_instance(
    base_storage_path: Path,
    worker_key: str,
    requester_id: str,
    *,
    strict: bool = False,
) -> bool:
    """Check one instance's owner record, propagating I/O failures in strict mode so callers can retry."""
    trusted_base_path = shared_storage_root(base_storage_path)
    scope_root = private_instance_scope_root_path(trusted_base_path, worker_key)
    try:
        identity = _load_identity(trusted_base_path, scope_root, _primary_record_path(trusted_base_path, scope_root))
    except (PrivateInstanceIdentityError, OSError) as exc:
        if strict and _is_record_io_error(exc):
            raise
        return False
    return identity == PrivateInstanceIdentity(worker_key, requester_id)


def _is_record_io_error(error: PrivateInstanceIdentityError | OSError) -> bool:
    return isinstance(error, OSError) or isinstance(error.__cause__, OSError)


def _worker_key_scope(worker_key: str) -> str:
    """Return the worker-scope segment of a validated ``v1:<tenant>:<scope>:...`` key."""
    return worker_key.split(":")[2]


def load_private_instance_identity(base_storage_path: Path, scope_root: Path) -> PrivateInstanceIdentity | None:
    """Load and validate the identity record for one private scope, if it exists."""
    trusted_base_path = shared_storage_root(base_storage_path)
    trusted_scope_root = _trusted_scope_root(trusted_base_path, scope_root, create=False)
    return _load_identity(trusted_base_path, trusted_scope_root, trusted_scope_root / _RECORD_FILENAME)


def _load_identity(trusted_base_path: Path, scope_root: Path, record_path: Path) -> PrivateInstanceIdentity | None:
    payload = load_private_instance_record_payload(record_path)
    if payload is None:
        return None
    identity = parse_private_instance_identity_payload(payload)
    _validate_identity(identity, trusted_base_path, scope_root)
    return identity


def _primary_record_path(trusted_base_path: Path, scope_root: Path) -> Path:
    """Return the primary's copy of one scope record, below the tracking directory that no worker mounts."""
    # Same storage-relative layout as `constants.primary_records_dir`, which needs runtime paths this store lacks.
    return trusted_base_path / "tracking" / scope_root.relative_to(trusted_base_path) / _RECORD_FILENAME


def _write_record(record_path: Path, identity: PrivateInstanceIdentity) -> None:
    write_json_file_durable(record_path, _identity_payload(identity), indent=2, sort_keys=True, trailing_newline=True)


def ensure_private_instance_identity(
    base_storage_path: Path,
    *,
    worker_key: str,
    requester_id: str,
) -> PrivateInstanceIdentity | None:
    """Create, validate, or deliberately leave undiscoverable one private scope record."""
    requested_identity = parse_private_instance_identity_payload(
        {"format": _RECORD_FORMAT, "version": _RECORD_VERSION, "worker_key": worker_key, "requester_id": requester_id},
    )
    trusted_base_path = shared_storage_root(base_storage_path)
    scope_root = private_instance_scope_root_path(trusted_base_path, worker_key)
    _validate_identity(requested_identity, trusted_base_path, scope_root)
    existing_identity = load_private_instance_identity(trusted_base_path, scope_root)
    if existing_identity is not None:
        identity = _matching_identity(existing_identity, requested_identity)
        # LEGACY_COMPAT: Private scope records without the primary's copy below `tracking/`.
        # Legacy format: only `private_instances/<scope>/.mindroom-private-instance.json`, which the static-runner sidecar can write.
        # Last legacy release: v2026.10.52; replacement: v2026.10.53 also keeps a copy at `tracking/private_instances/<scope>/.mindroom-private-instance.json`.
        # Handling: the requester's next materialization copies its matching record. Until then, exports are cleared
        # and auto-flush cannot discover the scope; the backfill prompts auto-flush to look again.
        # Coverage: tests/test_private_instance_identity.py::test_private_instances_for_agent_ignores_a_record_the_primary_never_wrote
        # and tests/test_memory_auto_flush.py::test_workspace_owner_backfill_flushes_existing_turns_for_all_agents_in_that_scope.
        primary_record = _primary_record_path(trusted_base_path, scope_root)
        if not primary_record.exists():
            # Keep registry imports free of session storage.
            from mindroom.session_storage.activity import PrivateOwnerBackfill, notify_session_activity  # noqa: PLC0415

            _write_record(primary_record, identity)
            notify_session_activity(PrivateOwnerBackfill(trusted_base_path))
        return identity

    trusted_scope_root = _trusted_scope_root(trusted_base_path, scope_root, create=True)
    # Sandbox runners can write private scopes and could hold a lock there forever, so it lives in the storage root.
    with advisory_file_lock(trusted_base_path / _LOCK_FILENAME):
        existing_identity = load_private_instance_identity(trusted_base_path, trusted_scope_root)
        if existing_identity is not None:
            return _matching_identity(existing_identity, requested_identity)
        if _scope_has_preexisting_data(trusted_scope_root):
            return None
        # The copy comes first, so a scope record the primary wrote always has one.
        _write_record(_primary_record_path(trusted_base_path, trusted_scope_root), requested_identity)
        _write_record(trusted_scope_root / _RECORD_FILENAME, requested_identity)
        return requested_identity


def _matching_identity(
    existing_identity: PrivateInstanceIdentity,
    requested_identity: PrivateInstanceIdentity,
) -> PrivateInstanceIdentity:
    """Return a matching identity or reject a normalized-key ownership collision."""
    if existing_identity != requested_identity:
        msg = "Private instance identity conflicts with the existing scope record"
        raise PrivateInstanceIdentityError(msg)
    return existing_identity


def _scope_has_preexisting_data(scope_root: Path) -> bool:
    """Return whether a recordless scope contains data beyond identity bookkeeping."""
    for entry in scope_root.iterdir():
        if entry.name == _RECORD_FILENAME:
            continue
        if entry.name.startswith(f"{_RECORD_FILENAME}.") and entry.name.endswith(".tmp"):
            continue
        return True
    return False


def _identity_payload(identity: PrivateInstanceIdentity) -> dict[str, object]:
    return {
        "format": _RECORD_FORMAT,
        "version": _RECORD_VERSION,
        "worker_key": identity.worker_key,
        "requester_id": identity.requester_id,
    }


def parse_private_instance_identity_payload(payload: object) -> PrivateInstanceIdentity:
    """Parse exact owner-record schema without authorizing its storage location."""
    if not isinstance(payload, dict):
        _raise_invalid_record("must use the exact schema")
    record = cast("dict[str, object]", payload)
    if set(record) != _RECORD_FIELDS:
        _raise_invalid_record("must use the exact schema")
    format_name, version = record["format"], record["version"]
    worker_key, requester_id = record["worker_key"], record["requester_id"]
    if format_name != _RECORD_FORMAT or type(version) is not int or version != _RECORD_VERSION:
        _raise_invalid_record("has an unsupported format or version")
    if not isinstance(worker_key, str) or not isinstance(requester_id, str) or not requester_id.strip():
        _raise_invalid_record("has invalid identity fields")
    return PrivateInstanceIdentity(worker_key, requester_id)


def load_private_instance_record_payload(record_path: Path, *, max_bytes: int = 65536) -> object | None:  # noqa: C901
    """Read a bounded strict record; callers must separately validate owner and location."""
    try:
        record_stat = record_path.lstat()
    except FileNotFoundError:
        return None
    except OSError as error:
        _raise_unreadable_record(error)
    if not stat.S_ISREG(record_stat.st_mode):
        _raise_invalid_record("must be a regular file")
    if record_stat.st_size > max_bytes:
        _raise_invalid_record("exceeds the size limit")
    try:
        # Non-blocking, so a FIFO swapped in after the type check fails the check below instead of stalling here.
        descriptor = os.open(record_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as error:
        _raise_unreadable_record(error)
    try:
        descriptor_stat = os.fstat(descriptor)
        if not stat.S_ISREG(descriptor_stat.st_mode) or (descriptor_stat.st_dev, descriptor_stat.st_ino) != (
            record_stat.st_dev,
            record_stat.st_ino,
        ):
            _raise_invalid_record("changed while being opened")
        with os.fdopen(descriptor, encoding="utf-8") as record_file:
            descriptor = -1
            raw_payload = record_file.read(max_bytes + 1)
            if len(raw_payload.encode("utf-8")) > max_bytes:
                _raise_invalid_record("exceeds the size limit")
    except (OSError, UnicodeDecodeError) as error:
        _raise_unreadable_record(error)
    finally:
        if descriptor != -1:
            os.close(descriptor)
    try:
        return json.loads(raw_payload, object_pairs_hook=object_with_unique_keys)
    except DuplicateJSONKeyError:
        _raise_invalid_record("contains duplicate JSON fields")
    except (json.JSONDecodeError, RecursionError) as error:
        _raise_unreadable_record(error)


def _trusted_scope_root(base_storage_path: Path, scope_root: Path, *, create: bool) -> Path:
    namespace_path = base_storage_path / "private_instances"
    candidate_scope_root = scope_root.expanduser().absolute()
    if candidate_scope_root.parent != namespace_path:
        _raise_invalid_record("is outside the trusted private-instance namespace")
    if not _validate_directory_entry(namespace_path, "private-instance namespace"):
        if not create:
            return candidate_scope_root
        create_directory_durable(namespace_path, mode=0o700)
        _validate_directory_entry(namespace_path, "private-instance namespace")
    if not _validate_directory_entry(candidate_scope_root, "private-instance scope root") and create:
        create_directory_durable(candidate_scope_root, mode=0o700)
        _validate_directory_entry(candidate_scope_root, "private-instance scope root")
    return candidate_scope_root


def _validate_directory_entry(path: Path, name: str) -> bool:
    try:
        path_stat = path.lstat()
    except FileNotFoundError:
        return False
    except OSError as error:
        _raise_unreadable_record(error)
    if stat.S_ISLNK(path_stat.st_mode) or not stat.S_ISDIR(path_stat.st_mode):
        _raise_invalid_record(f"has an invalid {name}")
    return True


def _validate_identity(identity: PrivateInstanceIdentity, base_storage_path: Path, scope_root: Path) -> None:
    if reconstruct_private_instance_worker_key(identity.worker_key, identity.requester_id) != identity.worker_key:
        _raise_invalid_record("does not match its requester")
    if scope_root.expanduser().absolute() != private_instance_scope_root_path(base_storage_path, identity.worker_key):
        _raise_invalid_record("does not match its scope location")


def reconstruct_private_instance_worker_key(worker_key: str, requester_id: str) -> str:
    """Derive the current key for an exact requester and recorded private scope."""
    parts = worker_key.split(":")
    if len(parts) < 4 or parts[0] != "v1" or not parts[1]:
        _raise_invalid_record("has an invalid worker key")
    tenant_id, scope = parts[1], _worker_key_scope(worker_key)
    if scope == "user":
        worker_scope: WorkerScope = "user"
        agent_name = "private-instance"
    elif scope == "user_agent":
        if len(parts) < 5 or not parts[-1]:
            _raise_invalid_record("has an invalid worker key")
        worker_scope = "user_agent"
        agent_name = parts[-1]
    else:
        _raise_invalid_record("does not use a private worker scope")
    reconstructed_worker_key = resolve_worker_key(
        worker_scope,
        ToolExecutionIdentity(
            channel="matrix",
            agent_name=agent_name,
            requester_id=requester_id,
            room_id=None,
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
            tenant_id=tenant_id,
        ),
        agent_name=agent_name,
    )
    if reconstructed_worker_key is None:
        _raise_invalid_record("has an invalid requester")
    return reconstructed_worker_key


def _raise_invalid_record(reason: str) -> NoReturn:
    msg = f"Private instance identity record {reason}"
    raise PrivateInstanceIdentityError(msg)


def _raise_unreadable_record(error: BaseException) -> NoReturn:
    msg = "Private instance identity record is unreadable"
    raise PrivateInstanceIdentityError(msg) from error
