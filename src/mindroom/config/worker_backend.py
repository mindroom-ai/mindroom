"""Worker backend selection from runtime configuration."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from mindroom.runtime_env_policy import KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY, WORKER_BACKEND_ENV

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

__all__ = ["WorkerBackendError", "WorkerBackendKind", "scratch_workers_enabled", "worker_backend_kind"]


class WorkerBackendError(RuntimeError):
    """Raised when a worker backend cannot satisfy a request."""


class WorkerBackendKind(StrEnum):
    """One worker backend that routed tool calls can run on."""

    STATIC_RUNNER = "static_runner"
    DOCKER = "docker"
    KUBERNETES = "kubernetes"

    @property
    def dedicated(self) -> bool:
        """Return whether this backend provisions a dedicated runtime per worker key."""
        return self is not WorkerBackendKind.STATIC_RUNNER


_KIND_BY_SELECTOR = {
    "": WorkerBackendKind.STATIC_RUNNER,
    "static": WorkerBackendKind.STATIC_RUNNER,
    "static_runner": WorkerBackendKind.STATIC_RUNNER,
    "shared_runner": WorkerBackendKind.STATIC_RUNNER,
    "static_sandbox_runner": WorkerBackendKind.STATIC_RUNNER,
    "docker": WorkerBackendKind.DOCKER,
    "k8s": WorkerBackendKind.KUBERNETES,
    "kubernetes": WorkerBackendKind.KUBERNETES,
}


def worker_backend_kind(runtime_paths: RuntimePaths) -> WorkerBackendKind:
    """Return the worker backend this runtime selects, raising on a selector value no backend answers to."""
    raw_value = runtime_paths.env_value(WORKER_BACKEND_ENV)
    kind = _KIND_BY_SELECTOR.get((raw_value or "").strip().lower())
    if kind is None:
        msg = f"Unsupported worker backend: {raw_value}"
        raise WorkerBackendError(msg)
    return kind


def scratch_workers_enabled(runtime_paths: RuntimePaths) -> bool:
    """Return whether Kubernetes was selected with an explicit scratch URL template."""
    return bool(runtime_paths.env_value(KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY["scratch_url_template"])) and (
        worker_backend_kind(runtime_paths) is WorkerBackendKind.KUBERNETES
    )
