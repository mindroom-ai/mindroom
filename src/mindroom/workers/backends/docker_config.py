"""Configuration helpers for the Docker worker backend."""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Literal, cast

from mindroom.config.worker_backend import WorkerBackendError
from mindroom.constants import (
    RuntimePaths,
    resolve_config_relative_path,
    runtime_env_values,
    runtime_paths_with_config_path,
    runtime_paths_with_storage_root,
)
from mindroom.credentials.manager import runtime_credentials_manager_key
from mindroom.runtime_env_policy import (
    DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY,
    SANDBOX_RUNTIME_ENV_BY_KEY,
    TAILNET_SSH_SECRET_ENV_NAMES,
    WORKER_BACKEND_ENV,
    WORKER_COMPUTER_ENABLED_ENV,
)
from mindroom.tool_system.worker_routing import worker_root_path
from mindroom.workers.backends._config_helpers import (
    read_bool_env,
    read_env,
    read_float_env,
    read_int_env,
    read_json_mapping_env,
)
from mindroom.workers.backends._dedicated_worker_common import (
    build_backend_config_signature,
    validate_dedicated_worker_extra_env,
)
from mindroom.workers.backends._lifecycle import DEFAULT_IDLE_TIMEOUT_SECONDS
from mindroom.workers.backends.worker_security import docker_worker_security_policy_signature
from mindroom.workers.models import LABEL_TAILNET_SSH, WORKER_SSH_PORT

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

__all__ = [
    "DOCKER_HOST_ALIAS",
    "DOCKER_RESERVED_EXTRA_ENV_NAMES",
    "LABEL_COMPONENT",
    "LABEL_IMAGE_REFERENCE",
    "LABEL_LAUNCH_CONFIG_HASH",
    "LABEL_MANAGED_BY",
    "LABEL_NAME",
    "LABEL_RUNTIME_NAMESPACE",
    "LABEL_STARTUP_MANIFEST_HASH",
    "LABEL_STORAGE_LAYOUT",
    "LABEL_STORAGE_LAYOUT_VALUE",
    "LABEL_WORKER_ID",
    "DockerWorkerBackendConfig",
    "docker_backend_cleanup_signature",
    "docker_backend_config_signature",
    "docker_primary_runtime_paths",
    "docker_worker_name_prefix",
    "docker_workers_root",
    "normalize_docker_name_prefix",
]

_DEFAULT_READY_TIMEOUT_SECONDS = 60.0
_DEFAULT_WORKER_PORT = 8766
_DEFAULT_STORAGE_MOUNT_PATH = "/app/worker"
_DEFAULT_CONFIG_PATH = "/app/config-host/config.yaml"
_DEFAULT_NAME_PREFIX = "mindroom-worker"
_DEFAULT_PUBLISH_HOST = "127.0.0.1"
# Workers reach the Docker host, where the MindRoom API usually listens, under this name.
DOCKER_HOST_ALIAS = "host.docker.internal"

_IMAGE_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["image"]
_PORT_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["port"]
_STORAGE_MOUNT_PATH_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["storage_mount_path"]
_CONFIG_PATH_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["config_path"]
_HOST_CONFIG_PATH_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["host_config_path"]
_IDLE_TIMEOUT_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["idle_timeout"]
_READY_TIMEOUT_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["ready_timeout"]
_NAME_PREFIX_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["name_prefix"]
_PUBLISH_HOST_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["publish_host"]
_ENDPOINT_HOST_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["endpoint_host"]
_USER_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["user"]
_SECURITY_POLICY_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["security_policy"]
_RUNTIME_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["runtime"]
_EXTRA_ENV_JSON_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["extra_env_json"]
_EXTRA_LABELS_JSON_ENV = DOCKER_WORKER_BACKEND_CONFIG_ENV_BY_KEY["extra_labels_json"]
DOCKER_RESERVED_EXTRA_ENV_NAMES = frozenset(
    {
        *TAILNET_SSH_SECRET_ENV_NAMES,
        SANDBOX_RUNTIME_ENV_BY_KEY["proxy_token"],
    },
)

# The labels the Docker backend stamps on each worker container, which operator labels must not override.
LABEL_COMPONENT = "mindroom.ai/component"
LABEL_MANAGED_BY = "app.mindroom.ai/managed-by"
LABEL_NAME = "app.mindroom.ai/name"
LABEL_WORKER_ID = "mindroom.ai/worker-id"
LABEL_LAUNCH_CONFIG_HASH = "mindroom.ai/launch-config-hash"
# Launch inputs no other run argument carries, labelled so that the launch hash covers them.
LABEL_STARTUP_MANIFEST_HASH = "mindroom.ai/startup-manifest-hash"
LABEL_IMAGE_REFERENCE = "mindroom.ai/image-reference"
LABEL_RUNTIME_NAMESPACE = "mindroom.ai/runtime-namespace"
# Containers that mount only workspaces; earlier releases mounted whole state roots.
LABEL_STORAGE_LAYOUT = "mindroom.ai/storage-layout"
LABEL_STORAGE_LAYOUT_VALUE = "workspaces"
_DOCKER_RESERVED_LABEL_NAMES = frozenset(
    {
        LABEL_COMPONENT,
        LABEL_MANAGED_BY,
        LABEL_NAME,
        LABEL_WORKER_ID,
        "mindroom.ai/worker-key",
        LABEL_LAUNCH_CONFIG_HASH,
        LABEL_STARTUP_MANIFEST_HASH,
        LABEL_IMAGE_REFERENCE,
        LABEL_RUNTIME_NAMESPACE,
        LABEL_STORAGE_LAYOUT,
        # Only a launch that passed the tailnet SSH rule carries the mark.
        LABEL_TAILNET_SSH,
    },
)


def _validate_docker_extra_labels(extra_labels: Mapping[str, str]) -> None:
    """Reject extra labels that would override backend-owned Docker metadata."""
    invalid_names = sorted(name for name in extra_labels if name in _DOCKER_RESERVED_LABEL_NAMES)
    if not invalid_names:
        return
    invalid_names_text = ", ".join(invalid_names)
    msg = f"Docker worker extra labels cannot override reserved labels: {invalid_names_text}"
    raise WorkerBackendError(msg)


def _validate_docker_mount_layout(*, storage_mount_path: str, config_path: str) -> None:
    """Reject projected-config mount layouts that overlap the writable worker state root."""
    storage_root = PurePosixPath(storage_mount_path)
    config_dir = PurePosixPath(config_path).parent
    if storage_root == config_dir or storage_root in config_dir.parents or config_dir in storage_root.parents:
        msg = (
            "Docker worker config_path must mount outside the worker storage root: "
            f"storage_mount_path={storage_mount_path}, config_path={config_path}"
        )
        raise WorkerBackendError(msg)


def _validate_docker_endpoint_host(*, endpoint_host: str) -> None:
    """Reject unusable endpoint hosts for worker health checks and returned handles."""
    if endpoint_host != "0.0.0.0":  # noqa: S104 - explicit wildcard bind host validation
        return
    msg = "Docker worker endpoint_host cannot be 0.0.0.0; set a reachable endpoint host explicitly."
    raise WorkerBackendError(msg)


def _read_host_config_path(runtime_paths: RuntimePaths, env: Mapping[str, str]) -> Path | None:
    configured = read_env(env, _HOST_CONFIG_PATH_ENV)
    if configured:
        resolved = resolve_config_relative_path(configured, runtime_paths)
        if not resolved.exists():
            msg = f"{_HOST_CONFIG_PATH_ENV} points to a missing file: {resolved}"
            raise WorkerBackendError(msg)
        if resolved.is_dir():
            msg = f"{_HOST_CONFIG_PATH_ENV} points to a directory, not a config file: {resolved}"
            raise WorkerBackendError(msg)
        return resolved
    runtime_config_path = runtime_paths.config_path.expanduser().resolve()
    if runtime_config_path.exists():
        return runtime_config_path
    return None


def _default_docker_user_for_os(os_name: str) -> str | None:
    if os_name == "posix":
        return f"{os.getuid()}:{os.getgid()}"
    return None


def _read_docker_user(env: Mapping[str, str]) -> str | None:
    raw_value = env.get(_USER_ENV)
    if raw_value is None:
        return _default_docker_user_for_os(os.name)
    normalized = raw_value.strip()
    return normalized or None


def normalize_docker_name_prefix(raw_value: str) -> str:
    """Normalize a configured Docker name prefix to container-safe characters."""
    normalized = re.sub(r"[^a-z0-9-]+", "-", raw_value.strip().lower()).strip("-")
    return normalized or _DEFAULT_NAME_PREFIX


def docker_worker_name_prefix(runtime_paths: RuntimePaths) -> str:
    """Read the naming setting without needing any other Docker configuration."""
    return read_env(runtime_env_values(runtime_paths), _NAME_PREFIX_ENV, _DEFAULT_NAME_PREFIX) or _DEFAULT_NAME_PREFIX


def docker_workers_root(base_storage_path: Path) -> Path:
    """Return the top-level workers directory used by the Docker backend."""
    return worker_root_path(base_storage_path, "__mindroom_root__").parent


def docker_primary_runtime_paths(
    runtime_paths: RuntimePaths,
    config: DockerWorkerBackendConfig,
    *,
    storage_root: Path,
) -> RuntimePaths:
    """Return the primary's runtime paths as the Docker backend uses them: its host config file and storage root."""
    if config.host_config_path is not None:
        runtime_paths = runtime_paths_with_config_path(runtime_paths, config.host_config_path)
    return runtime_paths_with_storage_root(runtime_paths, storage_root)


@dataclass(frozen=True, slots=True)
class DockerWorkerBackendConfig:
    """Resolved environment-backed configuration for the Docker provider."""

    image: str
    worker_port: int
    storage_mount_path: str
    config_path: str
    host_config_path: Path | None
    idle_timeout_seconds: float
    ready_timeout_seconds: float
    name_prefix: str
    publish_host: str
    endpoint_host: str
    user: str | None
    extra_env: dict[str, str]
    extra_labels: dict[str, str]
    security_policy: Literal["runtime_default", "computer"] = "runtime_default"
    runtime: str | None = None

    def __post_init__(self) -> None:
        """Validate worker identity, policy, mounts, labels, and endpoint host."""
        if self.worker_port == WORKER_SSH_PORT:
            msg = f"{_PORT_ENV} cannot be {WORKER_SSH_PORT}; that port is reserved for SSH."
            raise WorkerBackendError(msg)
        if self.security_policy not in {"runtime_default", "computer"}:
            msg = f"{_SECURITY_POLICY_ENV} must be runtime_default or computer; got {self.security_policy!r}."
            raise WorkerBackendError(msg)
        if self.user is not None:
            uid_part = self.user.partition(":")[0].strip()
            if not uid_part or re.fullmatch(r"root|[+-]?0+", uid_part):
                msg = (
                    f"Docker workers require a non-root user; got {self.user!r}. "
                    "Run the primary as a non-root user that owns its storage. "
                    f"If overriding {_USER_ENV}, ensure the non-root worker user can access its bind mounts."
                )
                raise WorkerBackendError(msg)
        _validate_docker_extra_labels(self.extra_labels)
        _validate_docker_mount_layout(
            storage_mount_path=self.storage_mount_path,
            config_path=self.config_path,
        )
        _validate_docker_endpoint_host(endpoint_host=self.endpoint_host)

    def validate_runtime_security(self, runtime_paths: RuntimePaths) -> None:
        """Require a compatible pool policy when Computer is enabled."""
        computer_enabled = runtime_paths.env_flag(WORKER_COMPUTER_ENABLED_ENV) or read_bool_env(
            self.extra_env,
            WORKER_COMPUTER_ENABLED_ENV,
        )
        if computer_enabled and self.security_policy != "computer":
            msg = f"{WORKER_COMPUTER_ENABLED_ENV}=true requires {_SECURITY_POLICY_ENV}=computer."
            raise WorkerBackendError(msg)

    @classmethod
    def from_runtime(cls, runtime_paths: RuntimePaths) -> DockerWorkerBackendConfig:
        """Build Docker worker configuration from one explicit runtime context."""
        env = runtime_env_values(runtime_paths)
        image = read_env(env, _IMAGE_ENV)
        if not image:
            msg = f"{_IMAGE_ENV} must be set when {WORKER_BACKEND_ENV}=docker."
            raise WorkerBackendError(msg)

        publish_host = read_env(env, _PUBLISH_HOST_ENV, _DEFAULT_PUBLISH_HOST) or _DEFAULT_PUBLISH_HOST
        endpoint_host = read_env(env, _ENDPOINT_HOST_ENV, publish_host) or publish_host
        extra_env = read_json_mapping_env(env, _EXTRA_ENV_JSON_ENV)
        validate_dedicated_worker_extra_env(
            extra_env,
            backend_name="Docker",
            extra_reserved_names=DOCKER_RESERVED_EXTRA_ENV_NAMES,
        )
        config = cls(
            image=image,
            worker_port=read_int_env(env, _PORT_ENV, _DEFAULT_WORKER_PORT),
            storage_mount_path=read_env(env, _STORAGE_MOUNT_PATH_ENV, _DEFAULT_STORAGE_MOUNT_PATH)
            or _DEFAULT_STORAGE_MOUNT_PATH,
            config_path=read_env(env, _CONFIG_PATH_ENV, _DEFAULT_CONFIG_PATH) or _DEFAULT_CONFIG_PATH,
            host_config_path=_read_host_config_path(runtime_paths, env),
            idle_timeout_seconds=read_float_env(env, _IDLE_TIMEOUT_ENV, DEFAULT_IDLE_TIMEOUT_SECONDS),
            ready_timeout_seconds=read_float_env(env, _READY_TIMEOUT_ENV, _DEFAULT_READY_TIMEOUT_SECONDS),
            name_prefix=docker_worker_name_prefix(runtime_paths),
            publish_host=publish_host,
            endpoint_host=endpoint_host,
            user=_read_docker_user(env),
            extra_env=extra_env,
            extra_labels=read_json_mapping_env(env, _EXTRA_LABELS_JSON_ENV),
            security_policy=cast(
                'Literal["runtime_default", "computer"]',
                read_env(env, _SECURITY_POLICY_ENV, "runtime_default"),
            ),
            runtime=read_env(env, _RUNTIME_ENV) or None,
        )
        config.validate_runtime_security(runtime_paths)
        return config


def docker_backend_cleanup_signature(
    config: DockerWorkerBackendConfig,
    runtime_paths: RuntimePaths,
) -> tuple[str, ...]:
    """Return the stable fields needed to find and retire an existing Docker worker.

    ``runtime_paths`` are the primary's paths as :func:`docker_primary_runtime_paths` returns them.
    """
    runtime_env = runtime_env_values(runtime_paths)
    return (
        "docker",
        normalize_docker_name_prefix(config.name_prefix),
        str(docker_workers_root(runtime_paths.storage_root)),
        runtime_env.get("DOCKER_HOST", ""),
        runtime_env.get("DOCKER_TLS_VERIFY", ""),
        runtime_env.get("DOCKER_CERT_PATH", ""),
    )


def docker_backend_config_signature(
    config: DockerWorkerBackendConfig,
    runtime_paths: RuntimePaths,
    *,
    auth_token: str | None,
) -> tuple[str, ...]:
    """Return a cache signature for one concrete Docker backend config.

    ``runtime_paths`` are the primary's paths as :func:`docker_primary_runtime_paths` returns them.
    """
    credentials_key = runtime_credentials_manager_key(runtime_paths)
    runtime_env = runtime_env_values(runtime_paths)
    security_policy_signature = (
        docker_worker_security_policy_signature() if config.security_policy == "computer" else ()
    )
    return build_backend_config_signature(
        prefix_parts=(
            "docker",
            *security_policy_signature,
            str(docker_workers_root(runtime_paths.storage_root)),
            str(credentials_key.shared_base_path),
            credentials_key.current_worker_key or "",
            str(credentials_key.current_worker_root or ""),
            runtime_env.get("DOCKER_HOST", ""),
            runtime_env.get("DOCKER_TLS_VERIFY", ""),
            runtime_env.get("DOCKER_CERT_PATH", ""),
        ),
        runtime_paths=runtime_paths,
        # Every parsed setting, so a change to any of them, now or added later, builds a new backend.
        json_values=({**asdict(config), "host_config_path": str(config.host_config_path or "")},),
        suffix_parts=(auth_token or "",),
    )
