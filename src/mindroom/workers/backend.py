"""Worker backend protocol."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from mindroom.config.worker_backend import WorkerBackendError
from mindroom.workers.models import WorkerMaintenanceResult

if TYPE_CHECKING:
    from mindroom.workers.models import ProgressSink, WorkerHandle, WorkerLaunchConfig, WorkerSpec, WorkerStatus

__all__ = [
    "AuxiliaryWorkerTouchError",
    "RetiringWorkerBackend",
    "WorkerBackend",
    "WorkerBackendDefaults",
    "WorkerBackendShuttingDownError",
    "WorkerStartTimeoutError",
    "begin_worker_backend_shutdown",
    "effective_idle_status",
    "filter_and_sort_worker_handles",
    "maintain_workers",
    "mirrored_credential_services",
    "worker_startup_timeout_seconds",
]


class AuxiliaryWorkerTouchError(RuntimeError):
    """An auxiliary worker's activity could not be refreshed, so maintenance must retry."""


class WorkerBackendShuttingDownError(WorkerBackendError):
    """Raised when worker startup is refused or interrupted by backend shutdown."""


class WorkerStartTimeoutError(WorkerBackendError):
    """Raised when a starting worker does not become ready within its backend's ready timeout."""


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

    def named_worker_inventory_key(self, worker_key: str, /) -> str:
        """Express one primary worker key in the namespace used by the backend's named worker inventory."""
        return worker_key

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
        stop: bool = True,
    ) -> WorkerHandle:
        """Record a worker failure; one from a start or incarnation the backend has since replaced may be ignored.

        ``startup_count`` and ``incarnation`` are those of the handle the failed request used.
        ``stop=False`` asks a dedicated backend to recheck readiness next time without stopping the worker,
        except for Kubernetes named workers, which must not silently reuse a replacement pod.
        """


@runtime_checkable
class _ShutdownSignalingWorkerBackend(Protocol):
    """Backend that can wake pending starts before its resources are released."""

    def begin_shutdown(self) -> None:
        """Wake pending starts without waiting for them."""


def begin_worker_backend_shutdown(backend: WorkerBackend) -> None:
    """Signal early shutdown when the backend supports it."""
    if isinstance(backend, _ShutdownSignalingWorkerBackend):
        backend.begin_shutdown()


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
