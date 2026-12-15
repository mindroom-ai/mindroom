"""Worker backend protocol."""

from __future__ import annotations

import math
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from mindroom.workers.models import WorkerMaintenanceResult

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from mindroom.workers.models import ProgressSink, WorkerHandle, WorkerLaunchConfig, WorkerSpec, WorkerStatus

__all__ = [
    "RetiringWorkerBackend",
    "WorkerBackend",
    "WorkerBackendDefaults",
    "WorkerBackendError",
    "WorkerReadinessCancelledError",
    "WorkerStartTimeoutError",
    "check_worker_readiness_cancelled",
    "effective_idle_status",
    "filter_and_sort_worker_handles",
    "maintain_workers",
    "mirrored_credential_services",
    "worker_readiness_cancellation",
    "worker_startup_timeout_seconds",
]


class WorkerBackendError(RuntimeError):
    """Raised when a worker backend cannot satisfy a request."""


class WorkerStartTimeoutError(WorkerBackendError):
    """Raised when a starting worker does not become ready within its backend's ready timeout."""


class WorkerReadinessCancelledError(WorkerBackendError):
    """A launch owner cancelled readiness and still owns retirement of the allocated worker."""


_readiness_cancel: ContextVar[Event | None] = ContextVar("worker_readiness_cancel", default=None)


@contextmanager
def worker_readiness_cancellation() -> Iterator[Callable[[], None]]:
    """Yield a cancellation signal for readiness polling in this launch's worker thread."""
    stop = Event()
    token = _readiness_cancel.set(stop)
    try:
        yield stop.set
    finally:
        _readiness_cancel.reset(token)


def check_worker_readiness_cancelled() -> None:
    """Stop retrying worker readiness without retiring resources the caller owns."""
    if (stop := _readiness_cancel.get()) is not None and stop.is_set():
        msg = "Worker readiness was cancelled."
        raise WorkerReadinessCancelledError(msg)


def mirrored_credential_services(spec: WorkerSpec, launch: WorkerLaunchConfig) -> frozenset[str]:
    """Return the shared credential services mirrored into the spec's dedicated worker launched from ``launch``."""
    return launch.grantable_credentials if spec.mirror_grantable_credentials and spec.sandbox is None else frozenset()


def effective_idle_status(
    status: WorkerStatus,
    last_used_at: float,
    idle_timeout_seconds: float,
    now: float,
) -> WorkerStatus:
    """Return the effective status after applying ready-worker idle timeout."""
    if status == "ready" and now - last_used_at >= idle_timeout_seconds:
        return "idle"
    return status


def filter_and_sort_worker_handles(handles: list[WorkerHandle], include_idle: bool) -> list[WorkerHandle]:
    """Apply idle filtering and newest-first worker list ordering."""
    filtered_handles = list(handles)
    if not include_idle:
        filtered_handles = [handle for handle in filtered_handles if handle.status != "idle"]
    return sorted(filtered_handles, key=lambda handle: handle.last_used_at, reverse=True)


class WorkerBackendDefaults(Protocol):
    """Shared defaults for backends without named workers."""

    # Deployment-wide limit across all agents and requesters; zero disables named workers.
    named_workers_max: int = 0

    def has_named_worker(self, _worker_key: str, /) -> bool:
        """Check whether one named worker exists and is not being removed."""
        return False

    def named_worker_keys(self) -> frozenset[str]:
        """List existing named workers, running or stopped, that are not being removed."""
        return frozenset()


@runtime_checkable
class RetiringWorkerBackend(Protocol):
    """Backend supporting exact worker retirement."""

    cleanup_locator: str | None

    def retire_worker(self, worker_key: str) -> None:
        """Destructively retire one exact worker and its backend-owned state."""


class WorkerBackend(WorkerBackendDefaults, Protocol):
    """Backend contract for realizing persistent workers."""

    backend_name: str
    cleanup_locator: str | None
    idle_timeout_seconds: float

    def shutdown(self) -> None:
        """Release backend-owned runtime resources before discarding this manager."""

    def ensure_worker(
        self,
        spec: WorkerSpec,
        *,
        now: float | None = None,
        progress_sink: ProgressSink | None = None,
    ) -> WorkerHandle:
        """Resolve or create the worker described by *spec*."""

    def touch_worker(self, worker_key: str, *, now: float | None = None) -> WorkerHandle | None:
        """Update last-used bookkeeping for *worker_key*."""

    def get_worker(self, worker_key: str, *, now: float | None = None) -> WorkerHandle | None:
        """Read one existing worker without refreshing its last use."""

    def list_workers(self, *, include_idle: bool = True, now: float | None = None) -> list[WorkerHandle]:
        """List known workers."""

    def cleanup_idle_workers(self, *, now: float | None = None) -> list[WorkerHandle]:
        """Apply idle cleanup to known workers."""

    def record_failure(
        self,
        worker_key: str,
        failure_reason: str,
        *,
        now: float | None = None,
        startup_count: int | None = None,
        incarnation: str | None = None,
    ) -> WorkerHandle:
        """Persist a worker failure; one from a start or incarnation the backend has since replaced may be ignored.

        ``startup_count`` and ``incarnation`` are those of the handle the failed request used.
        """


@runtime_checkable
class _StartupTimedWorkerBackend(Protocol):
    """Backend advertising a budget for its cold-start readiness phases."""

    @property
    def startup_timeout_seconds(self) -> object:
        """Read the combined readiness timeout for a fresh worker, excluding tool setup."""


def worker_startup_timeout_seconds(backend: object) -> float | None:
    """Return a finite positive startup budget, if the backend exposes one."""
    if not isinstance(backend, _StartupTimedWorkerBackend):
        return None
    timeout = backend.startup_timeout_seconds
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        return None
    try:
        seconds = float(timeout)
    except OverflowError:
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


@runtime_checkable
class _MaintainingWorkerBackend(Protocol):
    """Backends that own a maintenance pass richer than idle cleanup."""

    def maintain_workers(self, *, now: float | None = None) -> WorkerMaintenanceResult:
        """Run one backend-specific maintenance pass."""


def maintain_workers(backend: WorkerBackend, *, now: float | None = None) -> WorkerMaintenanceResult:
    """Run one maintenance pass, using the backend's own pass when it has one.

    Kept a function rather than a ``WorkerBackend`` default so the protocol stays
    structural: inheriting it would turn every doc-only method in this file into a
    ``None``-returning default that silently satisfies the interface.
    """
    if isinstance(backend, _MaintainingWorkerBackend):
        return backend.maintain_workers(now=now)
    return WorkerMaintenanceResult(cleaned=tuple(backend.cleanup_idle_workers(now=now)), reconciled=())
