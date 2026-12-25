"""Local persistent worker backend for the sandbox runner runtime."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
import threading
import time
import venv
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.config.worker_backend import WorkerBackendError
from mindroom.runtime_env_policy import SANDBOX_RUNTIME_ENV_BY_KEY
from mindroom.tool_system.worker_routing import worker_dir_name, worker_log_id
from mindroom.workers.backend import (
    WorkerBackend,
    WorkerBackendDefaults,
    effective_idle_status,
    filter_and_sort_worker_handles,
)
from mindroom.workers.backends._lifecycle import (
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    WorkerLifecycleState,
    WorkerLocks,
    initial_worker_lifecycle_state,
    mark_worker_failed,
    mark_worker_idle,
    mark_worker_ready,
    prepare_worker_ensure_lifecycle,
    touch_worker_lifecycle,
    worker_handle,
)
from mindroom.workers.backends._metadata_store import (
    list_worker_state_paths,
    load_worker_metadata,
    save_worker_metadata,
)
from mindroom.workers.models import (
    SANDBOX_RUNNER_API_ROOT,
    ProgressSink,
    WorkerHandle,
    WorkerSpec,
    WorkerStatus,
    normalize_sandbox_runner_api_root,
)

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

__all__ = [
    "LocalWorkerStatePaths",
    "ensure_local_script_worker_state_locked",
    "ensure_local_worker_state_locked",
    "get_local_worker_manager",
    "local_worker_state_paths_for_root",
    "local_worker_state_paths_from_handle",
]

_WORKER_INITIALIZATION_LOCKS = WorkerLocks()


@dataclass(frozen=True)
class LocalWorkerStatePaths:
    """Filesystem layout for one local worker."""

    root: Path
    workspace: Path
    venv_dir: Path
    cache_dir: Path
    metadata_dir: Path
    metadata_file: Path

    @property
    def tmp_dir(self) -> Path:
        """Return the disk-backed temp directory for tool subprocesses.

        Dedicated workers keep `/tmp` on a small in-memory tmpfs, so large temporary
        files such as pip's downloaded wheels go to the worker's state mount instead.
        """
        return self.cache_dir / "tmp"


@dataclass
class _LocalWorkerMetadata:
    worker_id: str
    worker_key: str
    endpoint: str
    backend_name: str
    lifecycle: WorkerLifecycleState


def _default_worker_root(runtime_paths: RuntimePaths) -> Path:
    return runtime_paths.storage_root.resolve() / "workers"


def _read_idle_timeout_seconds(runtime_paths: RuntimePaths) -> float:
    raw_timeout = runtime_paths.env_value(SANDBOX_RUNTIME_ENV_BY_KEY["worker_idle_timeout_seconds"])
    try:
        timeout = float(raw_timeout or DEFAULT_IDLE_TIMEOUT_SECONDS)
    except ValueError:
        timeout = DEFAULT_IDLE_TIMEOUT_SECONDS
    return max(1.0, timeout)


def _read_worker_api_root(runtime_paths: RuntimePaths) -> str:
    raw_api_root = runtime_paths.env_value(SANDBOX_RUNTIME_ENV_BY_KEY["worker_endpoint"]) or ""
    return normalize_sandbox_runner_api_root(raw_api_root) or SANDBOX_RUNNER_API_ROOT


def local_worker_state_paths_for_root(state_root: Path) -> LocalWorkerStatePaths:
    """Return the filesystem paths owned by one concrete worker runtime root."""
    resolved_root = state_root.expanduser().resolve()
    metadata_dir = resolved_root / "metadata"
    return LocalWorkerStatePaths(
        root=resolved_root,
        workspace=resolved_root / "workspace",
        venv_dir=resolved_root / "venv",
        cache_dir=resolved_root / "cache",
        metadata_dir=metadata_dir,
        metadata_file=metadata_dir / "worker.json",
    )


def _local_worker_state_paths(worker_key: str, *, worker_root: Path) -> LocalWorkerStatePaths:
    """Return the runtime-local filesystem paths owned by one worker key."""
    resolved_root = worker_root.expanduser().resolve()
    return local_worker_state_paths_for_root(resolved_root / worker_dir_name(worker_key))


def local_worker_state_paths_from_handle(handle: WorkerHandle) -> LocalWorkerStatePaths:
    """Resolve local runtime paths from a local worker handle."""
    state_root = handle.debug_metadata.get("state_root")
    if state_root is None:
        msg = f"Worker '{worker_log_id(handle.worker_key)}' does not expose local state metadata."
        raise WorkerBackendError(msg)
    return local_worker_state_paths_for_root(Path(state_root))


def _ensure_local_worker_directories(paths: LocalWorkerStatePaths) -> None:
    paths.workspace.mkdir(parents=True, exist_ok=True)
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    paths.tmp_dir.mkdir(exist_ok=True)
    paths.metadata_dir.mkdir(parents=True, exist_ok=True)


def _ensure_local_worker_state(paths: LocalWorkerStatePaths, venv_timeout_seconds: float | None = None) -> None:
    """Create the persistent directories and venv for one worker runtime root."""
    _ensure_local_worker_directories(paths)
    if (paths.venv_dir / "bin" / "python").exists():
        return

    try:
        _create_local_worker_venv(paths.venv_dir, venv_timeout_seconds)
    except Exception:
        # Creation writes the interpreter before seeding pip. A failed seed must
        # leave the next request able to retry without deleting user packages.
        (paths.venv_dir / "bin" / "python").unlink(missing_ok=True)
        raise


def _create_local_worker_venv(venv_dir: Path, timeout_seconds: float | None = None) -> None:
    """Seed pip from the interpreter's bundled wheel without index access."""
    uv_path = shutil.which("uv")
    bundled_pip_dir = Path(sysconfig.get_path("stdlib")) / "ensurepip" / "_bundled"
    if uv_path is None or not any(bundled_pip_dir.glob("pip-*.whl")):
        if timeout_seconds is not None:
            msg = "Only uv with a bundled pip creates a worker environment within a time limit."
            raise WorkerBackendError(msg)
        venv.EnvBuilder(with_pip=True, system_site_packages=True).create(venv_dir)
        return
    _create_uv_worker_venv(venv_dir, uv_path=uv_path, bundled_pip_dir=bundled_pip_dir, timeout_seconds=timeout_seconds)


def _ensure_local_script_worker_state(paths: LocalWorkerStatePaths) -> None:
    """Create run-scoped worker state with a fast unseeded uv virtualenv."""
    _ensure_local_worker_directories(paths)
    if (paths.venv_dir / "bin" / "python").exists():
        return

    uv_path = shutil.which("uv")
    if uv_path is None:
        msg = "uv is required to prepare run-scoped script workers."
        raise WorkerBackendError(msg)
    _create_uv_worker_venv(paths.venv_dir, uv_path=uv_path)


def _create_uv_worker_venv(
    venv_dir: Path,
    *,
    uv_path: str,
    bundled_pip_dir: Path | None = None,
    timeout_seconds: float | None = None,
) -> None:
    """Create a worker environment with optional offline pip seeding."""
    env = dict(os.environ)
    env.pop("UV_VENV_SEED", None)
    # Worker-owned packages must not alias other environments or the uv cache.
    seed_args = (
        [
            "--seed",
            "--no-index",
            "--find-links",
            str(bundled_pip_dir),
            "--allow-existing",
            "--link-mode",
            "copy",
        ]
        if bundled_pip_dir is not None
        else []
    )
    subprocess.run(
        [
            uv_path,
            "venv",
            "--no-project",
            "--no-config",
            "--offline",
            "--no-python-downloads",
            "--system-site-packages",
            "--python",
            sys.executable,
            *seed_args,
            str(venv_dir),
        ],
        check=True,
        env=env,
        timeout=timeout_seconds,
    )


def ensure_local_worker_state_locked(paths: LocalWorkerStatePaths, venv_timeout_seconds: float | None = None) -> None:
    """Create one worker runtime root under a shared per-worker initialization lock.

    ``venv_timeout_seconds`` ends a venv creation that is stuck, so that a later request creates it again.
    """
    with _worker_initialization_lock(paths):
        _ensure_local_worker_state(paths, venv_timeout_seconds)


def ensure_local_script_worker_state_locked(paths: LocalWorkerStatePaths) -> None:
    """Create run-scoped worker state under the shared initialization lock."""
    with _worker_initialization_lock(paths):
        _ensure_local_script_worker_state(paths)


def _worker_initialization_lock(paths: LocalWorkerStatePaths) -> threading.Lock:
    """Return the process-wide lock that serializes one worker root's initialization."""
    return _WORKER_INITIALIZATION_LOCKS.for_key(str(paths.root))


class _LocalWorkerBackend(WorkerBackendDefaults):
    """Persistent local worker backend used by the sandbox runner."""

    backend_name = "local_sandbox_runner"
    cleanup_locator: str | None = None

    def __init__(
        self,
        *,
        worker_root: Path,
        api_root: str,
        idle_timeout_seconds: float,
    ) -> None:
        self.worker_root = worker_root.expanduser().resolve()
        self.api_root = api_root
        self.idle_timeout_seconds = max(1.0, idle_timeout_seconds)
        self.worker_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def shutdown(self) -> None:
        """Local worker state is persistent; manager replacement does not need extra teardown."""
        return

    def ensure_worker(
        self,
        spec: WorkerSpec,
        *,
        now: float | None = None,
        progress_sink: ProgressSink | None = None,
    ) -> WorkerHandle:
        """Resolve or create one local worker."""
        if spec.sandbox is not None:
            msg = "Sandboxed workers require the kubernetes worker backend."
            raise WorkerBackendError(msg)
        del progress_sink
        timestamp = time.time() if now is None else now
        paths = _local_worker_state_paths(spec.worker_key, worker_root=self.worker_root)
        with _worker_initialization_lock(paths):
            with self._lock:
                metadata = self._load_metadata(paths) or self._default_metadata(spec.worker_key, timestamp)
                should_restart = self._effective_status(metadata, timestamp) != "ready"
                metadata.lifecycle = prepare_worker_ensure_lifecycle(
                    metadata.lifecycle,
                    now=timestamp,
                    should_restart=should_restart,
                )
                self._save_metadata(paths, metadata)

            try:
                _ensure_local_worker_state(paths)
            except Exception as exc:
                failure_reason = f"Failed to initialize worker '{worker_log_id(spec.worker_key)}': {exc}"
                with self._lock:
                    self._record_failure_locked(paths, spec.worker_key, failure_reason, now=timestamp)
                raise WorkerBackendError(failure_reason) from exc

            with self._lock:
                metadata.lifecycle = mark_worker_ready(metadata.lifecycle, now=timestamp)
                self._save_metadata(paths, metadata)
                return self._to_handle(metadata, paths, now=timestamp)

    def touch_worker(self, worker_key: str, *, now: float | None = None) -> WorkerHandle | None:
        """Refresh last-used bookkeeping for one local worker."""
        timestamp = time.time() if now is None else now
        paths = _local_worker_state_paths(worker_key, worker_root=self.worker_root)
        with _worker_initialization_lock(paths), self._lock:
            metadata = self._load_metadata(paths)
            if metadata is None:
                return None
            metadata.lifecycle = touch_worker_lifecycle(metadata.lifecycle, now=timestamp)
            self._save_metadata(paths, metadata)
            return self._to_handle(metadata, paths, now=timestamp)

    def get_worker(self, worker_key: str, *, now: float | None = None) -> WorkerHandle | None:
        """Read just the requested local worker's metadata."""
        timestamp = time.time() if now is None else now
        paths = _local_worker_state_paths(worker_key, worker_root=self.worker_root)
        with self._lock:
            metadata = self._load_metadata(paths)
            if metadata is None or metadata.worker_key != worker_key:
                return None
            return self._to_handle(metadata, paths, now=timestamp)

    def list_workers(self, *, include_idle: bool = True, now: float | None = None) -> list[WorkerHandle]:
        """List known local workers."""
        timestamp = time.time() if now is None else now
        with self._lock:
            handles = [
                self._to_handle(metadata, paths, now=timestamp)
                for paths in self._metadata_paths()
                if (metadata := self._load_metadata(paths)) is not None
            ]

        return filter_and_sort_worker_handles(handles, include_idle)

    def cleanup_idle_workers(self, *, now: float | None = None) -> list[WorkerHandle]:
        """Mark timed-out local workers idle."""
        timestamp = time.time() if now is None else now
        cleaned_workers: list[WorkerHandle] = []

        with self._lock:
            for paths in self._metadata_paths():
                metadata = self._load_metadata(paths)
                if metadata is None:
                    continue
                if metadata.lifecycle.status == "ready" and self._effective_status(metadata, timestamp) == "idle":
                    metadata.lifecycle = mark_worker_idle(metadata.lifecycle)
                    self._save_metadata(paths, metadata)
                    cleaned_workers.append(self._to_handle(metadata, paths, now=timestamp))

        return filter_and_sort_worker_handles(cleaned_workers, True)

    def record_failure(
        self,
        worker_key: str,
        failure_reason: str,
        *,
        now: float | None = None,
        startup_count: int | None = None,
        incarnation: str | None = None,
        stop: bool = True,
    ) -> WorkerHandle:
        """Persist one local worker failure."""
        del startup_count, incarnation, stop  # This backend never stops or replaces a worker.
        timestamp = time.time() if now is None else now
        paths = _local_worker_state_paths(worker_key, worker_root=self.worker_root)
        with _worker_initialization_lock(paths), self._lock:
            return self._record_failure_locked(paths, worker_key, failure_reason, now=timestamp)

    def _default_metadata(self, worker_key: str, now: float) -> _LocalWorkerMetadata:
        return _LocalWorkerMetadata(
            worker_id=worker_dir_name(worker_key),
            worker_key=worker_key,
            endpoint=f"{self.api_root}/execute",
            backend_name=self.backend_name,
            lifecycle=initial_worker_lifecycle_state(now=now),
        )

    def _metadata_paths(self) -> list[LocalWorkerStatePaths]:
        return list_worker_state_paths(
            self.worker_root,
            state_paths_from_root=local_worker_state_paths_for_root,
        )

    def _load_metadata(self, paths: LocalWorkerStatePaths) -> _LocalWorkerMetadata | None:
        return load_worker_metadata(paths, metadata_type=_LocalWorkerMetadata)

    def _save_metadata(self, paths: LocalWorkerStatePaths, metadata: _LocalWorkerMetadata) -> None:
        save_worker_metadata(paths, metadata)

    def _effective_status(self, metadata: _LocalWorkerMetadata, now: float) -> WorkerStatus:
        lifecycle = metadata.lifecycle
        return effective_idle_status(lifecycle.status, lifecycle.last_used_at, self.idle_timeout_seconds, now)

    def _record_failure_locked(
        self,
        paths: LocalWorkerStatePaths,
        worker_key: str,
        failure_reason: str,
        *,
        now: float,
    ) -> WorkerHandle:
        metadata = self._load_metadata(paths) or self._default_metadata(worker_key, now)
        metadata.lifecycle = mark_worker_failed(metadata.lifecycle, now=now, failure_reason=failure_reason)
        self._save_metadata(paths, metadata)
        return self._to_handle(metadata, paths, now=now)

    def _to_handle(self, metadata: _LocalWorkerMetadata, paths: LocalWorkerStatePaths, *, now: float) -> WorkerHandle:
        return worker_handle(
            worker_id=metadata.worker_id,
            worker_key=metadata.worker_key,
            lifecycle=metadata.lifecycle,
            endpoint=metadata.endpoint,
            auth_token=None,
            status=self._effective_status(metadata, now),
            backend_name=metadata.backend_name,
            debug_metadata={
                "api_root": self.api_root,
                "state_root": str(paths.root),
            },
        )


_local_worker_manager: WorkerBackend | None = None
_local_worker_manager_config: tuple[str, str, float] | None = None
_local_worker_manager_lock = threading.Lock()


def get_local_worker_manager(runtime_paths: RuntimePaths) -> WorkerBackend:
    """Return the local sandbox worker manager for the current config."""
    global _local_worker_manager, _local_worker_manager_config

    worker_root = _default_worker_root(runtime_paths)
    api_root = _read_worker_api_root(runtime_paths)
    idle_timeout_seconds = _read_idle_timeout_seconds(runtime_paths)
    config = (str(worker_root), api_root, idle_timeout_seconds)

    with _local_worker_manager_lock:
        if _local_worker_manager is None or _local_worker_manager_config != config:
            _local_worker_manager = _LocalWorkerBackend(
                worker_root=worker_root,
                api_root=api_root,
                idle_timeout_seconds=idle_timeout_seconds,
            )
            _local_worker_manager_config = config

    return _local_worker_manager
