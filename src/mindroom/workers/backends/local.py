"""Folder layout and virtualenv setup for one worker of the sandbox runner."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
import venv
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.config.worker_backend import WorkerBackendError
from mindroom.workers.backends._lifecycle import WorkerLocks

if TYPE_CHECKING:
    import threading

__all__ = [
    "LocalWorkerStatePaths",
    "ensure_local_script_worker_state_locked",
    "ensure_local_worker_state_locked",
    "local_worker_state_paths_for_root",
]

_WORKER_INITIALIZATION_LOCKS = WorkerLocks()


@dataclass(frozen=True)
class LocalWorkerStatePaths:
    """Filesystem layout for one local worker."""

    root: Path
    workspace: Path
    venv_dir: Path
    cache_dir: Path

    @property
    def tmp_dir(self) -> Path:
        """Return the disk-backed temp directory for tool subprocesses.

        Dedicated workers keep `/tmp` on a small in-memory tmpfs, so large temporary
        files such as pip's downloaded wheels go to the worker's state mount instead.
        """
        return self.cache_dir / "tmp"


def local_worker_state_paths_for_root(state_root: Path) -> LocalWorkerStatePaths:
    """Return the filesystem paths owned by one concrete worker runtime root."""
    resolved_root = state_root.expanduser().resolve()
    return LocalWorkerStatePaths(
        root=resolved_root,
        workspace=resolved_root / "workspace",
        venv_dir=resolved_root / "venv",
        cache_dir=resolved_root / "cache",
    )


def _ensure_local_worker_directories(paths: LocalWorkerStatePaths) -> None:
    paths.workspace.mkdir(parents=True, exist_ok=True)
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    paths.tmp_dir.mkdir(exist_ok=True)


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
