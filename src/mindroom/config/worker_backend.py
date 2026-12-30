"""Worker backend selection from runtime configuration."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

from mindroom.runtime_env_policy import (
    KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY,
    SANDBOX_RUNTIME_ENV_BY_KEY,
    SCRATCH_WORKER_AUTH_TOKEN_ENV,
    SCRATCH_WORKER_BACKEND_ENV,
    WORKER_BACKEND_ENV,
)

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths

__all__ = [
    "WorkerBackendError",
    "WorkerBackendKind",
    "auxiliary_scratch_auth_token",
    "auxiliary_scratch_selected",
    "scratch_workers_enabled",
    "worker_backend_kind",
]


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


def auxiliary_scratch_selected(runtime_paths: RuntimePaths) -> bool:
    """Whether the Docker primary explicitly selected the auxiliary Kubernetes shell lane."""
    return (
        runtime_paths.env_value(SCRATCH_WORKER_BACKEND_ENV, default="").strip().lower() == "kubernetes"
        and not runtime_paths.env_flag(SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"])
        and worker_backend_kind(runtime_paths) is WorkerBackendKind.DOCKER
    )


def auxiliary_scratch_auth_token(runtime_paths: RuntimePaths) -> str:
    """Require the auxiliary lane's explicit scratch URL and isolated runner authentication."""
    if not auxiliary_scratch_selected(runtime_paths):
        msg = "Auxiliary scratch requires an explicit Kubernetes opt-in on a Docker primary."
        raise WorkerBackendError(msg)
    url_env = KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY["scratch_url_template"]
    if not runtime_paths.env_value(url_env, default="").strip():
        msg = "Auxiliary scratch requires MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE."
        raise WorkerBackendError(msg)
    token = runtime_paths.env_value(SCRATCH_WORKER_AUTH_TOKEN_ENV, default="").strip()
    docker_token = runtime_paths.env_value(SANDBOX_RUNTIME_ENV_BY_KEY["proxy_token"], default="").strip()
    if not token or not docker_token or token == docker_token:
        msg = f"Auxiliary scratch requires {SCRATCH_WORKER_AUTH_TOKEN_ENV} distinct from the Docker runner token."
        raise WorkerBackendError(msg)
    return token
