"""Internal durable storage for private runtime identities."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, NoReturn, cast

from mindroom.atomic_file import atomic_write_bytes_at
from mindroom.file_locks import advisory_file_lock
from mindroom.json_utils import DuplicateJSONKeyError, object_with_unique_keys
from mindroom.path_confinement import (
    OS_NOISE_ENTRY_NAMES,
    open_directory_within_root,
    open_durable_directory_within_root,
    read_regular_file_within_root,
)
from mindroom.private_storage.workspace_reservations import (
    directory_is_missing,
    instance_is_mount_only,
    prepare_workspace,
    release_workspace_reservation,
    workspace_is_reserved,
)
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    WorkerScope,
    agent_scope_root_path,
    private_instance_scope_root_path,
    resolve_worker_key,
    resolved_worker_key_scope,
    shared_storage_root,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

__all__ = [
    "PRIVATE_INSTANCE_RECORD_FILENAME",
    "PrivateInstance",
    "PrivateInstanceIdentity",
    "PrivateInstanceIdentityError",
    "PrivateInstanceListing",
    "complete_private_workspace",
    "ensure_private_instance_anchor",
    "ensure_private_instance_identity",
    "is_recorded_private_instance",
    "load_private_instance_identity",
    "load_private_instance_record_payload",
    "load_private_instance_tracking_payload",
    "parse_private_instance_identity_payload",
    "prepare_private_user_workspaces",
    "private_instance_identity_payload",
    "private_instance_record_path",
    "private_instances_for_agent",
    "reconstruct_private_instance_worker_key",
    "scan_private_instances_for_agent",
]

PRIVATE_INSTANCE_RECORD_FILENAME: Final = ".mindroom-private-instance.json"
_LOCK_FILENAME: Final = ".mindroom-private-instance.lock"
_RECORD_FORMAT: Final = "mindroom-private-instance"
_RECORD_VERSION: Final = 1
_MAX_RECORD_BYTES = 65536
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

    ``requester_id`` is ``None`` when the primary scope record is missing,
    unreadable, invalid, or belongs to a different worker scope than the agent runs under
    today. ``scope_root`` is the workspace parent on the workspace volume.
    """

    scope_root: Path
    requester_id: str | None


@dataclass(frozen=True)
class PrivateInstanceListing:
    """Private instances found by a scan, with I/O failures that require a retry."""

    instances: tuple[PrivateInstance, ...]
    directory_errors: tuple[OSError, ...] = ()
    owner_errors: tuple[PrivateInstanceIdentityError | OSError, ...] = ()
    uncertain_scopes: frozenset[Path | None] = frozenset()  # None means the namespace could not be listed.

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
) -> PrivateInstanceListing:
    """Scan the private namespace, keeping healthy siblings when individual entries cannot be read."""
    trusted_base_path = shared_storage_root(base_storage_path)
    names = {agent_name, agent_scope_root_path(trusted_base_path, agent_name).name}
    instances: list[PrivateInstance] = []
    directory_errors: list[OSError] = []
    owner_errors: list[PrivateInstanceIdentityError | OSError] = []
    uncertain_scopes: set[Path | None] = set()
    # Workspace-only and state-only instances both count, but only tracking can identify an owner.
    scopes: dict[Path, bool] = {}  # Whether an agent root exists on the state volume.
    for namespace in (Path("private_instances"), Path("agent_state/private_instances")):
        for scope, path in _instance_scope_paths(trusted_base_path / namespace, names):
            if isinstance(path, OSError):
                directory_errors.append(path)
                uncertain_scopes.add(trusted_base_path / "private_instances" / scope if scope is not None else None)
            else:
                scopes[path.relative_to(trusted_base_path / namespace)] = namespace.parts[0] == "agent_state"
    for relative, has_state in sorted(scopes.items()):
        logical_path = trusted_base_path / "private_instances" / relative
        try:
            if not has_state and instance_is_mount_only(trusted_base_path, logical_path.relative_to(trusted_base_path)):
                continue
            identity = load_private_instance_identity(trusted_base_path, logical_path.parent)
            requester_id = (
                identity.requester_id
                if identity is not None and resolved_worker_key_scope(identity.worker_key) == worker_scope
                else None
            )
        except (PrivateInstanceIdentityError, OSError) as exc:
            if _is_record_io_error(exc):
                owner_errors.append(exc)
                uncertain_scopes.add(logical_path.parent)
            # Keep the root eligible for export cleanup, but do not verify a requester on tracking failure.
            requester_id = None
        instances.append(PrivateInstance(logical_path, requester_id))
    return PrivateInstanceListing(
        tuple(instances),
        directory_errors=tuple(directory_errors),
        owner_errors=tuple(owner_errors),
        uncertain_scopes=frozenset(uncertain_scopes),
    )


def _instance_scope_paths(instances_root: Path, names: set[str]) -> Iterator[tuple[str | None, Path | OSError]]:
    try:
        if _is_real_directory(instances_root):
            for scope_root in instances_root.iterdir():
                if scope_root.name not in OS_NOISE_ENTRY_NAMES:
                    yield from ((scope_root.name, entry) for entry in _instance_agent_roots(scope_root, names))
    except (FileNotFoundError, NotADirectoryError):
        return
    except OSError as exc:
        yield None, exc


def _instance_agent_roots(scope_root: Path, names: set[str]) -> Iterator[Path | OSError]:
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
        identity = load_private_instance_identity(trusted_base_path, scope_root)
    except (PrivateInstanceIdentityError, OSError) as exc:
        if strict and _is_record_io_error(exc):
            raise
        return False
    return identity == PrivateInstanceIdentity(worker_key, requester_id)


def _is_record_io_error(error: PrivateInstanceIdentityError | OSError) -> bool:
    return isinstance(error, OSError) or isinstance(error.__cause__, OSError)


def load_private_instance_tracking_payload(base: Path, scope_root: Path) -> object | None:
    """Read the primary-owned record for a scope without yet interpreting its payload."""
    record_path = private_instance_record_path(base, scope_root)
    return load_private_instance_record_payload(record_path.relative_to(base), dir_fd_root=base)


def load_private_instance_identity(base_storage_path: Path, scope_root: Path) -> PrivateInstanceIdentity | None:
    """Load and validate the identity record for one private scope, if it exists."""
    base = shared_storage_root(base_storage_path)
    payload = load_private_instance_tracking_payload(base, scope_root)
    if payload is None:
        return None
    identity = parse_private_instance_identity_payload(payload)
    _validate_identity(identity, base, scope_root)
    return identity


def private_instance_record_path(base: Path, scope_root: Path) -> Path:
    """Map a logical private scope to its sole owner record in primary tracking."""
    if scope_root.parent != base / "private_instances" or scope_root.name == "..":
        _raise_invalid_record("is outside the trusted private-instance namespace")
    return base / "tracking" / scope_root.relative_to(base) / PRIVATE_INSTANCE_RECORD_FILENAME


def prepare_private_user_workspaces(base: Path, worker_key: str, visible_workspaces: Sequence[Path]) -> None:
    """Prepare mount sources for an existing, exact user owner without activating new agent instances."""
    if resolved_worker_key_scope(worker_key) != "user":
        return
    scope = private_instance_scope_root_path(base, worker_key)
    relative_scope = scope.relative_to(base)
    missing = [
        workspace.relative_to(scope)
        for workspace in visible_workspaces
        if workspace.is_relative_to(scope)
        and len(workspace.relative_to(scope).parts) >= 2
        and directory_is_missing(base, workspace.relative_to(base))
    ]
    if not missing or not _scope_has_exact_owner(base, scope, worker_key):
        return
    with advisory_file_lock(base / "tracking" / _LOCK_FILENAME):
        if not _scope_has_exact_owner(base, scope, worker_key):
            return
        for workspace in missing:
            prepare_workspace(base, relative_scope / workspace.parts[0], relative_scope / workspace)


def _scope_has_exact_owner(base: Path, scope: Path, worker_key: str) -> bool:
    try:
        identity = load_private_instance_identity(base, scope)
    except (PrivateInstanceIdentityError, OSError):
        # A mount request cannot repair or adopt a missing or unverifiable owner.
        return False
    return identity is not None and identity.worker_key == worker_key


def ensure_private_instance_anchor(
    base: Path,
    identity: PrivateInstanceIdentity,
    agent_name: str,
    *,
    workspace: str | None = None,
) -> None:
    """Establish a real user workspace or state root before mount preparation can claim it."""
    if resolved_worker_key_scope(identity.worker_key) != "user":
        return
    base = shared_storage_root(base)
    agent_root = private_instance_scope_root_path(base, identity.worker_key).relative_to(base) / agent_name
    anchor = Path("agent_state") / agent_root if workspace is None else agent_root / workspace
    if directory_is_missing(base, anchor):
        with (
            advisory_file_lock(base / "tracking" / _LOCK_FILENAME),
            open_directory_within_root(base, anchor, create=True, mode=0o700),
        ):
            pass


def complete_private_workspace(base: Path, agent_root: Path, leaf: str) -> None:
    """Release a reservation after primary workspace scaffolding, without locking normal writes."""
    base = shared_storage_root(base)
    if workspace_is_reserved(base, agent_root, leaf):
        with advisory_file_lock(base / "tracking" / _LOCK_FILENAME):
            release_workspace_reservation(base, agent_root, leaf)


def ensure_private_instance_identity(
    base_storage_path: Path,
    *,
    worker_key: str,
    requester_id: str,
) -> PrivateInstanceIdentity | None:
    """Create, validate, or deliberately leave undiscoverable one private scope record."""
    requested_identity = parse_private_instance_identity_payload(
        private_instance_identity_payload(worker_key, requester_id),
    )
    trusted_base_path = shared_storage_root(base_storage_path)
    scope_root = private_instance_scope_root_path(trusted_base_path, worker_key)
    _validate_identity(requested_identity, trusted_base_path, scope_root)
    existing_identity = load_private_instance_identity(trusted_base_path, scope_root)
    if existing_identity is not None:
        return _matching_identity(existing_identity, requested_identity)

    with advisory_file_lock(trusted_base_path / "tracking" / _LOCK_FILENAME):
        existing_identity = load_private_instance_identity(trusted_base_path, scope_root)
        if existing_identity is not None:
            return _matching_identity(existing_identity, requested_identity)
        relative_scope = scope_root.relative_to(trusted_base_path)
        # LEGACY_COMPAT: v2026.10.52 and earlier kept the owner only in the worker-writable scope.
        # Only an authenticated materialization can backfill its matching record into primary tracking.
        legacy = load_private_instance_record_payload(
            relative_scope / PRIVATE_INSTANCE_RECORD_FILENAME,
            dir_fd_root=trusted_base_path,
        )
        if legacy is not None:
            legacy_identity = parse_private_instance_identity_payload(legacy)
            _validate_identity(legacy_identity, trusted_base_path, scope_root)
            _matching_identity(legacy_identity, requested_identity)
        elif any(
            _scope_has_preexisting_data(trusted_base_path, relative)
            for relative in (
                relative_scope,
                Path("agent_state") / relative_scope,
            )
        ):
            return None
        record = private_instance_record_path(trusted_base_path, scope_root)
        payload = (
            json.dumps(private_instance_identity_payload(worker_key, requester_id), indent=2, sort_keys=True) + "\n"
        ).encode()
        with open_durable_directory_within_root(
            trusted_base_path,
            record.parent.relative_to(trusted_base_path),
            mode=0o700,
        ) as directory:
            atomic_write_bytes_at(directory, record.name, payload)
            os.fsync(directory)
    if legacy is not None:
        # Keep registry imports free of session storage.
        from mindroom.session_storage.activity import PrivateOwnerBackfill, notify_session_activity  # noqa: PLC0415

        notify_session_activity(PrivateOwnerBackfill(trusted_base_path))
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


def _scope_has_preexisting_data(base: Path, scope: Path) -> bool:
    """Do not grant ownership of existing workspace or agent data without a record."""
    try:
        with open_directory_within_root(base, scope) as directory:
            return bool(set(os.listdir(directory)) - {PRIVATE_INSTANCE_RECORD_FILENAME})  # noqa: PTH208
    except FileNotFoundError:
        return False
    except OSError as exc:
        _raise_unreadable_record(exc)


def private_instance_identity_payload(worker_key: str, requester_id: str) -> dict[str, object]:
    """Build the current owner-record payload."""
    return {
        "format": _RECORD_FORMAT,
        "version": _RECORD_VERSION,
        "worker_key": worker_key,
        "requester_id": requester_id,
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


def load_private_instance_record_payload(
    record_path: Path,
    *,
    dir_fd_root: Path | None = None,
) -> object | None:
    """Read bounded, strict JSON without following links below the supplied root."""
    root = record_path.parent if dir_fd_root is None else dir_fd_root
    relative = Path(record_path.name) if dir_fd_root is None else record_path
    try:
        with open_directory_within_root(root, relative.parent) as directory:
            info = os.stat(relative.name, dir_fd=directory, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                _raise_invalid_record("must be a regular file")
            raw_payload = read_regular_file_within_root(directory, relative.name, max_bytes=_MAX_RECORD_BYTES)
    except FileNotFoundError:
        return None
    except PrivateInstanceIdentityError:
        raise
    except (OSError, ValueError) as error:
        _raise_unreadable_record(error)
    return _decode_record(raw_payload)


def _decode_record(raw_payload: bytes) -> object:
    """Decode the exact bytes of a size-bounded owner record."""
    try:
        payload = json.loads(raw_payload.decode("utf-8"), object_pairs_hook=object_with_unique_keys)
    except DuplicateJSONKeyError:
        _raise_invalid_record("contains duplicate JSON fields")
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        _raise_unreadable_record(error)
    if payload is None:
        _raise_invalid_record("must not be null")
    return payload


def _validate_identity(
    identity: PrivateInstanceIdentity,
    base_storage_path: Path,
    scope_root: Path,
) -> None:
    """Verify that the identity reconstructs exactly and matches its logical scope directory."""
    if reconstruct_private_instance_worker_key(identity.worker_key, identity.requester_id) != identity.worker_key:
        _raise_invalid_record("does not match its requester")
    if scope_root.expanduser().absolute() != private_instance_scope_root_path(base_storage_path, identity.worker_key):
        _raise_invalid_record("does not match its scope location")


def reconstruct_private_instance_worker_key(worker_key: str, requester_id: str) -> str:
    """Derive the current key for an exact requester and recorded private scope."""
    parts = worker_key.split(":")
    if len(parts) < 4 or parts[0] != "v1" or not parts[1]:
        _raise_invalid_record("has an invalid worker key")
    tenant_id, scope = parts[1:3]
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
