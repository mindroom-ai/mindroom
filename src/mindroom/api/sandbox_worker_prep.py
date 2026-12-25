"""Sandbox runner worker preparation and lease helpers."""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fastapi import HTTPException

from mindroom.api import sandbox_exec
from mindroom.config.worker_backend import WorkerBackendError
from mindroom.logging_config import get_logger
from mindroom.path_confinement import resolve_path_within_root
from mindroom.tool_system.worker_routing import (
    requires_explicit_private_agent_visibility,
    visible_workspace_roots,
    worker_dir_name,
    worker_log_id,
)
from mindroom.workers.backends.local import (
    LocalWorkerStatePaths,
    ensure_local_script_worker_state_locked,
    ensure_local_worker_state_locked,
    local_worker_state_paths_for_root,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.agent_policy import ResolvedAgentPolicy
    from mindroom.constants import RuntimePaths

__all__ = [
    "PreparedWorkerRequest",
    "WorkerRequestPreparationError",
    "consume_credential_lease",
    "create_credential_lease",
    "normalize_request_worker_key",
    "prepare_script_worker",
    "prepare_worker_request",
]

logger = get_logger(__name__)

_MAX_LEASE_TTL_SECONDS = 3600


@dataclass
class _CredentialLease:
    """In-memory lease for short-lived credential overrides."""

    lease_id: str
    tool_name: str
    function_name: str
    credential_overrides: dict[str, Any]
    expires_at: float
    uses_remaining: int


# NOTE: In-process dict — leases are not shared across multiple uvicorn workers.
# The sandbox runner must be deployed with a single worker for lease correctness.
_LEASES_BY_ID: dict[str, _CredentialLease] = {}
_LEASES_LOCK = threading.Lock()


@dataclass(frozen=True)
class PreparedWorkerRequest:
    """Prepared worker state reused across validation and dispatch.

    ``base_dir`` is the request's ``base_dir`` confined to the worker root or one of its visible workspaces, or the
    worker's default workspace when the request named none.
    """

    paths: LocalWorkerStatePaths
    base_dir: Path


class WorkerRequestPreparationError(ValueError):
    """Raised when one worker-backed execute request cannot be prepared."""

    def __init__(
        self,
        message: str,
        *,
        failure_kind: Literal["tool", "worker"] = "tool",
    ) -> None:
        super().__init__(message)
        self.failure_kind = failure_kind


def _bounded_ttl_seconds(raw_ttl_seconds: int) -> int:
    """Clamp a requested lease TTL to the supported range."""
    return max(1, min(_MAX_LEASE_TTL_SECONDS, raw_ttl_seconds))


def _bounded_max_uses(raw_max_uses: int) -> int:
    """Clamp a requested lease usage count to the supported range."""
    return max(1, min(10, raw_max_uses))


def _cleanup_expired_leases(now: float) -> None:
    """Remove expired in-memory credential leases."""
    expired_ids = [lease_id for lease_id, lease in _LEASES_BY_ID.items() if lease.expires_at <= now]
    for lease_id in expired_ids:
        _LEASES_BY_ID.pop(lease_id, None)


def create_credential_lease(
    *,
    tool_name: str,
    function_name: str,
    credential_overrides: dict[str, Any],
    ttl_seconds: int,
    max_uses: int,
) -> _CredentialLease:
    """Create and store one bounded short-lived credential lease."""
    now = time.time()
    lease = _CredentialLease(
        lease_id=secrets.token_urlsafe(24),
        tool_name=tool_name,
        function_name=function_name,
        credential_overrides=dict(credential_overrides),
        expires_at=now + _bounded_ttl_seconds(ttl_seconds),
        uses_remaining=_bounded_max_uses(max_uses),
    )
    with _LEASES_LOCK:
        _cleanup_expired_leases(now)
        _LEASES_BY_ID[lease.lease_id] = lease
    return lease


def consume_credential_lease(
    lease_id: str,
    *,
    tool_name: str,
    function_name: str,
) -> dict[str, object]:
    """Consume one lease use and return its credential overrides."""
    now = time.time()
    with _LEASES_LOCK:
        _cleanup_expired_leases(now)
        lease = _LEASES_BY_ID.get(lease_id)
        if lease is None:
            raise HTTPException(status_code=400, detail="Credential lease is invalid or expired.")
        if lease.tool_name != tool_name or lease.function_name != function_name:
            raise HTTPException(status_code=400, detail="Credential lease does not match tool/function.")

        lease.uses_remaining -= 1
        if lease.uses_remaining <= 0:
            _LEASES_BY_ID.pop(lease_id, None)

    return dict(lease.credential_overrides)


def _prepare_worker(
    worker_key: str,
    runtime_paths: RuntimePaths,
    *,
    run_scoped_script: bool = False,
) -> LocalWorkerStatePaths:
    """Ensure a worker's folder and virtualenv exist and return its paths."""
    dedicated_worker_key = sandbox_exec.runner_dedicated_worker_key(runtime_paths)
    if dedicated_worker_key is None:
        worker_kind = "worker"
        state_root = runtime_paths.storage_root.resolve() / "workers" / worker_dir_name(worker_key)
    else:
        if worker_key != dedicated_worker_key:
            msg = f"Dedicated sandbox worker is pinned to '{worker_log_id(dedicated_worker_key)}' but received '{worker_log_id(worker_key)}'."
            raise WorkerBackendError(msg)
        worker_kind = "dedicated worker"
        state_root = sandbox_exec.runner_dedicated_worker_root(runtime_paths)
    paths = local_worker_state_paths_for_root(state_root)
    try:
        if run_scoped_script:
            ensure_local_script_worker_state_locked(paths)
        else:
            ensure_local_worker_state_locked(paths)
    except Exception as exc:
        failure_reason = f"Failed to initialize {worker_kind} '{worker_log_id(worker_key)}': {exc}"
        raise WorkerBackendError(failure_reason) from exc
    return paths


def prepare_script_worker(worker_key: str, runtime_paths: RuntimePaths) -> None:
    """Prepare one run-scoped script worker with its lightweight runtime."""
    _prepare_worker(worker_key, runtime_paths, run_scoped_script=True)


def normalize_request_worker_key(
    worker_key: str | None,
    runtime_paths: RuntimePaths,
) -> str | None:
    """Fill in the pinned worker key for dedicated worker pods when omitted."""
    if worker_key is not None:
        return worker_key
    return sandbox_exec.runner_dedicated_worker_key(runtime_paths)


def _resolve_worker_base_dir(
    paths: LocalWorkerStatePaths,
    storage_root: Path,
    worker_key: str,
    requested_base_dir: str | None,
    workspace_roots: tuple[Path, ...],
) -> Path:
    """Resolve the effective base_dir inside one visible workspace or the worker root."""
    if requested_base_dir is None:
        return paths.workspace.resolve()

    raw_path = Path(requested_base_dir).expanduser()
    if raw_path.is_absolute():
        candidate = raw_path.resolve()
    elif workspace_roots:
        candidate = (storage_root.resolve() / raw_path).resolve()
    else:
        msg = f"base_dir requires a resolved worker key with visible workspaces: {worker_log_id(worker_key)}"
        raise ValueError(msg)

    for root in (paths.root.resolve(), *workspace_roots):
        # Workspaces authorize their configured location, not a linked replacement.
        if root.resolve() != root:
            continue
        try:
            return resolve_path_within_root(root, candidate, symlinks="internal")
        except ValueError:
            continue
    msg = f"base_dir must stay inside a visible workspace or the worker root: {requested_base_dir}"
    raise ValueError(msg)


def _explicit_private_agent_names(
    worker_key: str,
    private_agent_names: frozenset[str] | None,
) -> frozenset[str]:
    """Require explicit private-agent visibility for user-agent worker resolution."""
    if not requires_explicit_private_agent_visibility(worker_key):
        return frozenset()
    if private_agent_names is None:
        msg = f"user_agent workers require explicit private-agent visibility: {worker_log_id(worker_key)}"
        raise ValueError(msg)
    return private_agent_names


def prepare_worker_request(
    *,
    worker_key: str,
    base_dir: str | None,
    runtime_paths: RuntimePaths,
    agent_policies: Mapping[str, ResolvedAgentPolicy],
    private_agent_names: frozenset[str] | None = None,
) -> PreparedWorkerRequest:
    """Prepare one worker-backed request for execution, confining its ``base_dir``."""
    try:
        paths = _prepare_worker(worker_key, runtime_paths)
    except WorkerBackendError as exc:
        logger.warning("sandbox_worker_initialization_failed", worker=worker_log_id(worker_key), exc_info=True)
        dedicated_worker_key = sandbox_exec.runner_dedicated_worker_key(runtime_paths)
        failure_kind: Literal["tool", "worker"] = "worker"
        if dedicated_worker_key is not None and worker_key != dedicated_worker_key:
            failure_kind = "tool"
        raise WorkerRequestPreparationError(str(exc), failure_kind=failure_kind) from exc

    try:
        storage_root = sandbox_exec.runner_storage_root(runtime_paths)
        confined_base_dir = _resolve_worker_base_dir(
            paths,
            storage_root,
            worker_key,
            base_dir,
            visible_workspace_roots(
                storage_root,
                worker_key,
                agent_policies,
                private_agent_names=_explicit_private_agent_names(worker_key, private_agent_names),
            ),
        )
    except (FileNotFoundError, TypeError, ValueError) as exc:
        raise WorkerRequestPreparationError(str(exc)) from exc

    return PreparedWorkerRequest(paths=paths, base_dir=confined_base_dir)
