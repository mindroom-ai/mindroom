"""Docker-backed worker backend for dedicated local worker containers."""

from __future__ import annotations

import functools
import hashlib
import hmac
import importlib
import ipaddress
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Protocol, cast

import httpx

from mindroom.constants import (
    RuntimePaths,
    runtime_env_values,
    runtime_paths_with_storage_root,
    sandbox_startup_manifest_path,
    secret_path_env_names,
)
from mindroom.credentials.manager import (
    get_runtime_credentials_manager,
    sync_shared_credentials_to_worker,
)
from mindroom.logging_config import get_logger
from mindroom.path_confinement import open_directory_within_root
from mindroom.redaction import redact_sensitive_text
from mindroom.runtime_env_policy import KUBERNETES_POD_LIMIT_ENV_NAMES, SANDBOX_RUNTIME_ENV_BY_KEY
from mindroom.tool_system.dependencies import ensure_optional_deps, optional_dependency_environment
from mindroom.tool_system.worker_routing import (
    WORKER_SHARED_CREDENTIALS_DIRNAME,
    resolved_worker_key_scope,
    worker_dir_name,
    worker_key_agent_name,
    worker_log_id,
)
from mindroom.workers.backend import (
    WorkerAllocationUncertainError,
    WorkerBackendDefaults,
    WorkerBackendError,
    WorkerReadinessCancelledError,
    WorkerStartTimeoutError,
    check_worker_readiness_cancelled,
    filter_and_sort_worker_handles,
    mirrored_credential_services,
    run_cancellable_worker_probe,
)
from mindroom.workers.backend_kinds import WorkerBackendKind
from mindroom.workers.backends._dedicated_worker_common import (
    plan_scoped_workspace_mounts,
    plan_shared_directory_mounts,
    resolve_state_scope_worker_key,
    retire_pinned_worker,
    stable_json_digest,
    subagent_worker_expired,
    tailnet_ssh_marked,
    validate_dedicated_worker_extra_env,
    validate_unique_worker_visible_paths,
)
from mindroom.workers.backends._lifecycle import (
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
from mindroom.workers.backends.dedicated_launch import (
    DedicatedWorkerLayout,
    dedicated_worker_runner_env,
    dedicated_worker_startup_manifest_hash,
    dedicated_worker_startup_runtime_paths,
    write_dedicated_worker_startup_manifest,
)
from mindroom.workers.backends.docker_config import (
    DOCKER_HOST_ALIAS,
    DOCKER_RESERVED_EXTRA_ENV_NAMES,
    LABEL_COMPONENT,
    LABEL_IMAGE_REFERENCE,
    LABEL_LAUNCH_CONFIG_HASH,
    LABEL_MANAGED_BY,
    LABEL_NAME,
    LABEL_RUNTIME_NAMESPACE,
    LABEL_STARTUP_MANIFEST_HASH,
    LABEL_STORAGE_LAYOUT,
    LABEL_STORAGE_LAYOUT_VALUE,
    LABEL_WORKER_ID,
    DockerWorkerBackendConfig,
    docker_backend_cleanup_signature,
    docker_backend_config_signature,
    docker_primary_runtime_paths,
    docker_worker_name_prefix,
    docker_workers_root,
    normalize_docker_name_prefix,
)
from mindroom.workers.backends.docker_projection import PROJECTED_CONFIGS_DIRNAME, DockerProjectionManager
from mindroom.workers.backends.legacy_docker_worker_metadata import migrate_legacy_docker_worker_records
from mindroom.workers.backends.local import LocalWorkerStatePaths, local_worker_state_paths_for_root
from mindroom.workers.backends.worker_security import (
    docker_worker_default_security_options,
    docker_worker_security_options,
)
from mindroom.workers.compatibility import WorkerProtocolMismatch, ready_worker_protocol_mismatch
from mindroom.workers.models import (
    LABEL_TAILNET_SSH,
    SANDBOX_RUNNER_API_ROOT,
    WORKER_SSH_PORT,
    ConfiguredWorkerBackend,
    WorkerSshEndpoint,
)
from mindroom.workers.progress import WorkerStartReporter, WorkerWarmupProgress
from mindroom.workers.worker_retirement import open_worker_state_root

if TYPE_CHECKING:
    import ssl
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from mindroom.workers.backends._dedicated_worker_common import ScopedWorkspaceMount, SharedDirectoryMount
    from mindroom.workers.models import (
        ProgressSink,
        WorkerHandle,
        WorkerLaunchConfig,
        WorkerSpec,
        WorkerStatus,
    )

    class _DockerContainer(Protocol):
        attrs: dict[str, object]
        status: str
        id: str

        def reload(self) -> None: ...

        def start(self) -> None: ...

        def stop(self, timeout: int = 10) -> None: ...

        def remove(self, force: bool = True) -> None: ...

        def logs(self, *, tail: int = ...) -> bytes: ...

    class _DockerContainersApi(Protocol):
        def get(self, name: str) -> _DockerContainer: ...

        def list(self, **kwargs: object) -> Sequence[_DockerContainer]: ...

        def create(self, image: str, **kwargs: object) -> _DockerContainer: ...

    class _DockerImage(Protocol):
        id: str

    class _DockerImagesApi(Protocol):
        def get(self, name: str) -> _DockerImage: ...

        def pull(self, name: str) -> _DockerImage: ...

    class _DockerNetwork(Protocol):
        attrs: dict[str, object]
        id: str

        def remove(self) -> None: ...

    class _DockerNetworksApi(Protocol):
        def get(self, name: str) -> _DockerNetwork: ...

        def create(
            self,
            name: str,
            *,
            driver: str,
            options: dict[str, str],
            labels: dict[str, str],
        ) -> _DockerNetwork: ...

    class _DockerApiClient(Protocol):
        timeout: float

    class _DockerClient(Protocol):
        containers: _DockerContainersApi
        images: _DockerImagesApi
        networks: _DockerNetworksApi
        api: _DockerApiClient

        def close(self) -> None: ...

    class _DockerErrors(Protocol):
        DockerException: type[Exception]
        NotFound: type[Exception]


logger = get_logger(__name__)

_READY_POLL_INTERVAL_SECONDS = 1.0
_DOCKER_REQUEST_TIMEOUT_SECONDS = 3.0
_DOCKER_SHUTDOWN_TIMEOUT_SECONDS = 5.0
_READY_WORKER_REVALIDATE_SECONDS = 300.0
_CONTAINER_LOG_EXCERPT_MAX_CHARS = 4096
_REAL_HTTPX_CLIENT = httpx.Client


@functools.lru_cache(maxsize=4)
def _cached_default_ssl_context(
    cache_key: tuple[str, int, int, int, int] | None,
) -> ssl.SSLContext:
    del cache_key
    return httpx.create_ssl_context(verify=True)


def _default_ssl_context() -> ssl.SSLContext:
    if os.environ.get("SSL_CERT_DIR"):
        return httpx.create_ssl_context(verify=True)
    ssl_cert_file = os.environ.get("SSL_CERT_FILE")
    if not ssl_cert_file:
        return _cached_default_ssl_context(None)
    try:
        stat_result = Path(ssl_cert_file).stat()
    except OSError:
        return httpx.create_ssl_context(verify=True)
    return _cached_default_ssl_context(
        (ssl_cert_file, stat_result.st_dev, stat_result.st_ino, stat_result.st_mtime_ns, stat_result.st_size),
    )


def _open_health_http_client(*, timeout: float) -> httpx.Client:
    client_factory = httpx.Client
    if client_factory is _REAL_HTTPX_CLIENT:
        return client_factory(timeout=timeout, verify=_default_ssl_context())
    return client_factory(timeout=timeout)


class _WorkerImageIncompatibleError(WorkerBackendError):
    """A ready worker answered the health check with another protocol."""

    def __init__(self, mismatch: WorkerProtocolMismatch) -> None:
        super().__init__(mismatch.error)
        self.mismatch = mismatch


_TOKEN_ENV_NAME = SANDBOX_RUNTIME_ENV_BY_KEY["proxy_token"]
_DEDICATED_WORKER_KEY_ENV = SANDBOX_RUNTIME_ENV_BY_KEY["dedicated_worker_key"]

# Worker containers get a read-only root filesystem. The image's /app tree stays
# owned by the runtime user so trusted primaries can install tool extras into it,
# but in a worker that would let tool code replace runner code the runner imports
# later, and a stopped container keeps its writable layer across restarts. Only the
# bind mounts and this private /tmp stay writable. The tmpfs is RAM-backed and
# workers have no memory limit, so its size is capped.
_WORKER_TMPFS = {"/tmp": "rw,nosuid,nodev,mode=1777,size=1g"}  # noqa: S108
# Minimal-mode shells call the MindRoom API back, which usually listens on the Docker host.
_WORKER_EXTRA_HOSTS = {DOCKER_HOST_ALIAS: "host-gateway"}
_WORKER_NETWORK_ICC_OPTION = "com.docker.network.bridge.enable_icc"
_WORKER_NETWORK_BRIDGE_NAME_OPTION = "com.docker.network.bridge.name"
# Only the image command is replaced, so the image's init entrypoint stays PID 1 and reaps orphaned children.
_WORKER_COMMAND = ["/app/run-sandbox-runner.sh"]

# Backend-owned control state lives beside the worker roots, never inside one.
# Each worker root is bind-mounted read-write into its own container, so any
# lifecycle state kept there would be rewritable by the untrusted tool code the
# container runs.
_WORKER_CONTROL_DIRNAME = ".mindroom-worker-control"

# A worker container name is the prefix, a dash, and a digest, in at most 63 characters.
_CONTAINER_NAME_DIGEST_LENGTH = 24
_CONTAINER_NAME_PREFIX_MAX_LENGTH = 63 - 1 - _CONTAINER_NAME_DIGEST_LENGTH

_DOCKER_DEPENDENCIES = ["docker"]
_DOCKER_EXTRA = "docker"

__all__ = [
    "check_docker_workers_absent_for_storage_upgrade",
    "configure_docker_worker_backend",
    "container_config_labels",
    "list_docker_worker_containers",
    "migrate_docker_worker_metadata",
]


def _runtime_namespace_for_workers_root(workers_root: Path) -> str:
    resolved_workers_root = workers_root.expanduser().resolve()
    return hashlib.sha256(str(resolved_workers_root).encode("utf-8")).hexdigest()[:12]


def _runtime_namespace_filters(workers_root: Path) -> dict[str, list[str]]:
    """Return the ``containers.list`` filters that select every container in one runtime's namespace."""
    return {"label": [f"{LABEL_RUNTIME_NAMESPACE}={_runtime_namespace_for_workers_root(workers_root)}"]}


def container_config_labels(container: _DockerContainer) -> dict[str, str]:
    """Return the string labels recorded on one container."""
    config = container.attrs.get("Config")
    if not isinstance(config, dict):
        return {}
    labels = cast("dict[str, object]", config).get("Labels")
    if not isinstance(labels, dict):
        return {}
    return {
        name: value
        for name, value in cast("dict[str, object]", labels).items()
        if isinstance(name, str) and isinstance(value, str)
    }


def _container_name_prefix(prefix: str) -> str:
    """Return the prefix every worker container name starts with: the normalized prefix, cut to the name cap."""
    return normalize_docker_name_prefix(prefix)[:_CONTAINER_NAME_PREFIX_MAX_LENGTH].rstrip("-")


def _container_name_for_worker(worker_key: str, *, prefix: str, runtime_namespace: str) -> str:
    digest = hashlib.sha256(f"{runtime_namespace}:{worker_key}".encode()).hexdigest()[:_CONTAINER_NAME_DIGEST_LENGTH]
    return f"{_container_name_prefix(prefix)}-{digest}"


def _launch_hash(image: str, arguments: Mapping[str, object]) -> str:
    """Return the digest of one ``containers.run`` call, given without its launch-hash label."""
    return stable_json_digest({"image": image, **arguments})


def _ensure_docker_dependencies(runtime_paths: RuntimePaths) -> None:
    """Install the optional Docker SDK runtime when needed."""
    try:
        ensure_optional_deps(_DOCKER_DEPENDENCIES, _DOCKER_EXTRA, runtime_paths)
    except ImportError as exc:
        raise WorkerBackendError(str(exc)) from exc


def _load_docker_client_and_errors(
    *,
    runtime_paths: RuntimePaths,
    timeout_seconds: float | None = None,
    ensure_dependencies: bool = True,
) -> tuple[_DockerClient, _DockerErrors]:
    if ensure_dependencies:
        _ensure_docker_dependencies(runtime_paths)
    try:
        with optional_dependency_environment():
            docker_module = importlib.import_module("docker")
            docker_errors = cast("_DockerErrors", importlib.import_module("docker.errors"))
    except ModuleNotFoundError as exc:
        msg = (
            "The Docker worker backend could not import the Docker SDK. "
            "Install the optional 'docker' extra before starting the primary."
        )
        raise WorkerBackendError(msg) from exc

    docker_from_env = cast("Callable[..., _DockerClient]", docker_module.from_env)
    try:
        kwargs: dict[str, object] = {"environment": runtime_env_values(runtime_paths)}
        if timeout_seconds is not None:
            kwargs["timeout"] = timeout_seconds
        client = docker_from_env(**kwargs)
    except docker_errors.DockerException as exc:
        msg = f"Failed to initialize Docker client: {exc}"
        raise WorkerBackendError(msg) from exc
    return client, docker_errors


@dataclass(frozen=True, slots=True)
class _DockerWorkerPaths:
    """Filesystem layout for one Docker worker.

    ``state`` is the worker root bind-mounted read-write into the container, so
    untrusted tool code owns every byte below it. The control metadata this
    backend reads back therefore lives under ``root``, a directory beside the
    worker roots that is never mounted into any container.
    """

    state: LocalWorkerStatePaths
    root: Path
    metadata_dir: Path
    metadata_file: Path


def _docker_worker_paths(workers_root: Path, worker_dir: str) -> _DockerWorkerPaths:
    """Return the state and control paths owned by one Docker worker directory."""
    control_root = workers_root / _WORKER_CONTROL_DIRNAME / worker_dir
    metadata_dir = control_root / "metadata"
    return _DockerWorkerPaths(
        state=local_worker_state_paths_for_root(workers_root / worker_dir),
        root=control_root,
        metadata_dir=metadata_dir,
        metadata_file=metadata_dir / "worker.json",
    )


@dataclass
class _DockerWorkerMetadata:
    """One worker's control record; its endpoint, port, and container ID are read from the live container."""

    worker_id: str
    worker_key: str
    container_name: str
    lifecycle: WorkerLifecycleState


def _new_worker_metadata(worker_key: str, container_name: str, now: float) -> _DockerWorkerMetadata:
    return _DockerWorkerMetadata(
        worker_id=container_name,
        worker_key=worker_key,
        container_name=container_name,
        lifecycle=initial_worker_lifecycle_state(now=now),
    )


def _migrate_worker_metadata(workers_root: Path, *, prefix: str, blockers: list[str] | None = None) -> None:
    def create_idle_record(worker_key: str) -> None:
        paths = _docker_worker_paths(workers_root, worker_dir_name(worker_key))
        if paths.root.is_symlink() or paths.metadata_dir.is_symlink():
            msg = f"Refusing linked Docker control record directory: {paths.metadata_dir}"
            raise ValueError(msg)
        name = _container_name_for_worker(worker_key, prefix=prefix, runtime_namespace=namespace)
        metadata = _new_worker_metadata(worker_key, name, time.time())
        metadata.lifecycle = mark_worker_idle(metadata.lifecycle)
        save_worker_metadata(paths, metadata, ensure_root=True, create_only=True)

    namespace = _runtime_namespace_for_workers_root(workers_root)
    migrate_legacy_docker_worker_records(
        workers_root,
        control_root=workers_root / _WORKER_CONTROL_DIRNAME,
        create_idle_record=create_idle_record,
        blockers=blockers,
    )


def migrate_docker_worker_metadata(runtime_paths: RuntimePaths, *, blockers: list[str] | None = None) -> None:
    """Bring preexisting Docker worker metadata up to date without opening a Docker client."""
    workers_root = docker_workers_root(runtime_paths.storage_root)
    _migrate_worker_metadata(workers_root, prefix=docker_worker_name_prefix(runtime_paths), blockers=blockers)


def _set_docker_request_timeout(client: _DockerClient, timeout_seconds: float) -> None:
    try:
        client.api.timeout = timeout_seconds
    except (AttributeError, TypeError) as exc:
        msg = "Docker client does not expose a bounded request timeout."
        raise WorkerBackendError(msg) from exc


@functools.cache
def _docker_transport_errors() -> tuple[type[Exception], ...]:
    # The optional SDK uses requests for transport, and does not wrap these failures in DockerException.
    from requests import exceptions  # noqa: PLC0415

    return exceptions.ConnectionError, exceptions.Timeout


def _shutdown_time_left(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        msg = "Docker worker shutdown deadline expired before removal was confirmed."
        raise WorkerBackendError(msg)
    return remaining


def check_docker_workers_absent_for_storage_upgrade(
    runtime_paths: RuntimePaths,
    *,
    timeout_seconds: float,
) -> None:
    """Verify no containers remain in this runtime namespace, without changing state."""
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        msg = "Docker worker preflight timeout must be a positive finite number."
        raise WorkerBackendError(msg)
    deadline = time.monotonic() + timeout_seconds

    def remaining() -> float:
        value = deadline - time.monotonic()
        if value <= 0:
            msg = "Docker worker preflight timed out before absence was verified."
            raise WorkerBackendError(msg)
        return value

    workers_root = docker_workers_root(runtime_paths.storage_root.expanduser().resolve())
    client, _docker_errors = _load_docker_client_and_errors(
        runtime_paths=runtime_paths,
        timeout_seconds=remaining(),
        ensure_dependencies=False,
    )
    _set_docker_request_timeout(client, remaining())
    try:
        containers = client.containers.list(
            all=True,
            sparse=True,
            filters=_runtime_namespace_filters(workers_root),
        )
    except Exception as exc:
        msg = f"Failed to verify Docker worker absence: {exc}"
        raise WorkerBackendError(msg) from exc
    remaining()
    if not isinstance(containers, list):
        msg = "Docker worker preflight returned an invalid container inventory."
        raise WorkerBackendError(msg)
    if containers:
        msg = "Remove all Docker worker containers in this runtime namespace before the private-storage upgrade."
        raise WorkerBackendError(msg)


def list_docker_worker_containers(runtime_paths: RuntimePaths) -> Sequence[_DockerContainer]:
    """List every container, running or stopped, in this runtime's namespace."""
    workers_root = docker_workers_root(runtime_paths.storage_root.expanduser().resolve())
    client, _docker_errors = _load_docker_client_and_errors(runtime_paths=runtime_paths)
    return client.containers.list(
        all=True,
        filters=_runtime_namespace_filters(workers_root),
    )


def configure_docker_worker_backend(
    runtime_paths: RuntimePaths,
    *,
    auth_token: str | None,
    storage_root: Path,
) -> ConfiguredWorkerBackend:
    """Read the Docker backend's settings once: the manager they identify, the workers it owns, and its build."""
    config = DockerWorkerBackendConfig.from_runtime(runtime_paths)
    storage_root = storage_root.expanduser().resolve()
    primary_runtime_paths = docker_primary_runtime_paths(runtime_paths, config, storage_root=storage_root)
    return ConfiguredWorkerBackend(
        signature=docker_backend_config_signature(config, primary_runtime_paths, auth_token=auth_token),
        cleanup_signature=docker_backend_cleanup_signature(config, primary_runtime_paths),
        build=lambda current_launch: _DockerWorkerBackend(
            config=config,
            auth_token=auth_token,
            current_launch=current_launch,
            storage_root=storage_root,
            runtime_paths=runtime_paths,
        ),
    )


@dataclass(frozen=True, slots=True)
class _DockerLaunch:
    """One worker container's ``containers.run`` call: the image ID it passes and exactly its keyword arguments.

    ``launch_hash`` digests the image and every argument but the launch-hash label that carries it, so a
    container whose label differs from a launch rendered now was run with some other argument.
    """

    image: str
    arguments: dict[str, object]
    launch_hash: str


@dataclass(frozen=True, slots=True)
class _ReadyWorkerCacheEntry:
    spec: WorkerSpec
    launch_digest: str
    container_name: str
    container_id: str
    host_port: int
    ssh_port: int | None
    ssh: bool
    validated_at: float
    workspace_mounts: tuple[ScopedWorkspaceMount, ...]
    shared_directory_mounts: tuple[SharedDirectoryMount, ...]


@dataclass(frozen=True, slots=True)
class _WorkerContainerState:
    """What one ensure finds for its worker, evaluated once before it acts.

    ``current`` holds when the owned container was run with the launch rendered now and its config projection
    is still intact on disk; a rebuilt projection keeps its pathname, which a running bind mount does not follow.
    ``image_id`` is the configured image's local ID, or None when it is not local.
    """

    container: _DockerContainer | None
    current: bool
    image_id: str | None
    mounts: list[tuple[Path, str, bool]]


def _require_unsandboxed_docker_spec(spec: WorkerSpec) -> None:
    if spec.sandbox is not None:
        msg = "Sandboxed workers require the kubernetes worker backend."
        raise WorkerBackendError(msg)


class _DockerWorkerBackend(WorkerBackendDefaults):
    """Docker-backed worker provider for dedicated local sandbox-runner containers."""

    backend_name = WorkerBackendKind.DOCKER.value
    cleanup_locator: str | None = None

    def __init__(
        self,
        *,
        config: DockerWorkerBackendConfig,
        auth_token: str | None,
        current_launch: Callable[[], WorkerLaunchConfig],
        storage_root: Path,
        runtime_paths: RuntimePaths,
    ) -> None:
        if auth_token is None:
            msg = "A worker auth token is required for Docker workers."
            raise WorkerBackendError(msg)
        validate_dedicated_worker_extra_env(
            config.extra_env,
            backend_name="Docker",
            extra_reserved_names=DOCKER_RESERVED_EXTRA_ENV_NAMES,
        )

        if len(normalize_docker_name_prefix(config.name_prefix)) > _CONTAINER_NAME_PREFIX_MAX_LENGTH:
            logger.warning(
                "MINDROOM_DOCKER_WORKER_NAME_PREFIX is too long, so worker container names start with only part of it",
                max_length=_CONTAINER_NAME_PREFIX_MAX_LENGTH,
                container_name_prefix=_container_name_prefix(config.name_prefix),
            )

        self.config = config
        self._worker_layout = DedicatedWorkerLayout(
            dedicated_root=config.storage_mount_path,
            config_path=config.config_path,
            worker_port=config.worker_port,
        )
        self._current_launch = current_launch
        self.auth_token = auth_token
        self.idle_timeout_seconds = config.idle_timeout_seconds
        self.startup_timeout_seconds = config.ready_timeout_seconds
        self._storage_root = storage_root.expanduser().resolve()
        self._workers_root = docker_workers_root(self._storage_root)
        self._control_root = self._workers_root / _WORKER_CONTROL_DIRNAME
        self._runtime_paths = docker_primary_runtime_paths(runtime_paths, config, storage_root=self._storage_root)
        config.validate_runtime_security(self._runtime_paths)
        self._client, self._docker_errors = _load_docker_client_and_errors(
            runtime_paths=self._runtime_paths,
            timeout_seconds=_DOCKER_REQUEST_TIMEOUT_SECONDS,
        )
        self._worker_locks = WorkerLocks()
        self._network_lock = threading.Lock()
        self._metadata_lock = threading.Lock()
        self._ready_workers: dict[str, _ReadyWorkerCacheEntry] = {}
        self._ready_workers_lock = threading.Lock()
        self._progress = WorkerWarmupProgress(self.backend_name)
        self._projection_manager = DockerProjectionManager(
            config=config,
            projected_configs_root=self._workers_root / PROJECTED_CONFIGS_DIRNAME,
            runtime_paths=self._runtime_paths,
        )
        # The primary's own environment declares the credentials it grants; the worker's config file may live
        # beside another `.env`, so only the storage root is rebased.
        self._credentials_manager = get_runtime_credentials_manager(
            runtime_paths_with_storage_root(runtime_paths, self._storage_root),
        )
        self._runtime_namespace = _runtime_namespace_for_workers_root(self._workers_root)
        self._workers_root.mkdir(parents=True, exist_ok=True)
        _migrate_worker_metadata(self._workers_root, prefix=self.config.name_prefix)

    def shutdown(self) -> None:
        """Remove backend-owned containers, then their network, before discarding this Docker manager."""
        self.shutdown_before(time.monotonic() + _DOCKER_SHUTDOWN_TIMEOUT_SECONDS)

    def shutdown_before(self, deadline: float) -> None:
        """Join removals using one deadline, retaining ownership metadata for unconfirmed removals."""
        with self._ready_workers_lock:
            self._ready_workers.clear()
        failures: list[str] = []
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="docker-worker-shutdown") as pool:
            removals = {pool.submit(self._shutdown_worker, paths, deadline): paths for paths in self._metadata_paths()}
            for removal, paths in removals.items():
                try:
                    removal.result()
                except Exception as exc:
                    failures.append(f"{paths.root.name}: {str(exc) or type(exc).__name__}")
        if not failures:
            name = self._worker_network_name()
            try:
                with self._shutdown_client(self._network_lock, deadline) as client:
                    network = client.networks.get(name)
                    if self._owns_worker_network(network):
                        _set_docker_request_timeout(client, _shutdown_time_left(deadline))
                        network.remove()
            except self._docker_errors.NotFound:
                pass
            except (self._docker_errors.DockerException, WorkerBackendError, *_docker_transport_errors()) as exc:
                failures.append(f"Failed to remove Docker worker network '{name}': {exc}")
        if failures:
            failure_text = "; ".join(failures)
            msg = f"Failed to shut down Docker workers: {failure_text}"
            raise WorkerBackendError(msg)

    @contextmanager
    def _shutdown_client(self, lock: threading.Lock, deadline: float) -> Iterator[_DockerClient]:
        """Use a private SDK session so concurrent workers never overwrite each other's timeouts."""
        if not lock.acquire(timeout=_shutdown_time_left(deadline)):
            msg = "Docker worker shutdown deadline expired waiting for the worker lock."
            raise WorkerBackendError(msg)
        try:
            client, _ = _load_docker_client_and_errors(
                runtime_paths=self._runtime_paths,
                timeout_seconds=_shutdown_time_left(deadline),
                ensure_dependencies=False,
            )
            try:
                _set_docker_request_timeout(client, _shutdown_time_left(deadline))
                yield client
            finally:
                client.close()
        finally:
            lock.release()

    def _shutdown_worker(self, paths: _DockerWorkerPaths, deadline: float) -> None:
        metadata = self._load_metadata(paths)
        if metadata is None:
            return
        with self._shutdown_client(self._worker_locks.for_key(metadata.worker_key), deadline) as client:
            self._invalidate_ready_worker(metadata.worker_key)
            metadata = self._load_metadata(paths)
            if metadata is None:
                return
            name = self._container_name_for_worker(metadata.worker_key)
            container = self._read_container(name, client=client)
            if container is not None and self._container_ownership_matches(
                container,
                container_name=name,
                worker_key=metadata.worker_key,
            ):
                _set_docker_request_timeout(client, _shutdown_time_left(deadline))
                self._remove_container(container)
            metadata.lifecycle = mark_worker_idle(metadata.lifecycle)
            self._save_metadata(paths, metadata)

    def ensure_worker(  # noqa: C901, PLR0915 - one startup attempt and its recovery under the worker lock
        self,
        spec: WorkerSpec,
        *,
        now: float | None = None,
        progress_sink: ProgressSink | None = None,
    ) -> WorkerHandle:
        """Resolve or start the worker container for one worker key, from the launch applied once its lock is held."""
        _require_unsandboxed_docker_spec(spec)
        timestamp = time.time() if now is None else now
        # A caller waiting behind another's start of this worker is sent that start's progress.
        with self._progress.subscribed(spec.worker_key, progress_sink), self._worker_locks.for_key(spec.worker_key):
            launch = self._current_launch()
            paths = self._worker_paths(spec.worker_key)
            cached_handle = self._reuse_cached_ready_worker(spec, launch, now=timestamp, paths=paths)
            if cached_handle is not None:
                return cached_handle
            self._invalidate_ready_worker(spec.worker_key)
            # Docker creates missing bind sources as root, so shared workspaces exist before any plan.
            workspace_mounts = self._plan_workspace_mounts(spec, launch, create_shared=True)
            shared_directory_mounts = self._plan_shared_directory_mounts(spec, launch)
            ssh = self._ssh_marked(spec, launch)
            metadata = self._load_metadata(paths, expected_worker_key=spec.worker_key) or self._default_metadata(
                spec.worker_key,
                timestamp,
            )
            self._sync_metadata_identity(metadata)
            state = self._worker_container_state(paths, spec=spec, launch=launch)

            cold_start = not state.current or not self._container_is_running(state.container)
            metadata.lifecycle = prepare_worker_ensure_lifecycle(
                metadata.lifecycle,
                now=timestamp,
                should_restart=cold_start or metadata.lifecycle.status == "failed",
            )
            self._save_metadata(paths, metadata)
            reporter: WorkerStartReporter | None = None
            if cold_start:
                reporter = self._progress.start_reporter(spec)

            try:
                sync_shared_credentials_to_worker(
                    spec.worker_key,
                    allowed_services=mirrored_credential_services(spec, launch),
                    credentials_manager=self._credentials_manager,
                )
                container = self._ensure_container(paths, spec=spec, launch=launch, state=state)
                try:
                    self._wait_for_ready(container, on_poll_tick=None if reporter is None else reporter.on_poll_tick)
                except _WorkerImageIncompatibleError as stale_error:
                    metadata.lifecycle = prepare_worker_ensure_lifecycle(
                        metadata.lifecycle,
                        now=timestamp,
                        should_restart=True,
                    )
                    self._save_metadata(paths, metadata)
                    if reporter is None:
                        reporter = self._progress.start_reporter(spec)
                    container = self._relaunch_after_stale_image(
                        paths,
                        spec=spec,
                        launch=launch,
                        image_id=state.image_id,
                        mismatch=stale_error.mismatch,
                    )
                    # A worker is replaced once; a replacement that still mismatches fails the request.
                    self._wait_for_ready(container, on_poll_tick=reporter.on_poll_tick)
            except Exception as exc:
                self._invalidate_ready_worker(spec.worker_key)
                failure_reason = str(exc)
                if reporter is not None:
                    reporter.finish(exc)
                if isinstance(exc, WorkerReadinessCancelledError | WorkerAllocationUncertainError):
                    raise
                check_worker_readiness_cancelled()
                self._record_failure_locked(paths, metadata, failure_reason, now=timestamp)
                if isinstance(exc, WorkerBackendError):
                    raise
                raise WorkerBackendError(failure_reason) from exc

            if reporter is not None:
                reporter.finish(None)
            metadata.lifecycle = mark_worker_ready(metadata.lifecycle, now=timestamp)
            self._save_metadata(paths, metadata)
            handle = self._to_handle(metadata, container, now=timestamp, paths=paths)
            host_port = self._container_host_port(container, self.config.worker_port)
            if handle.status == "ready" and host_port is not None:
                self._store_ready_worker(
                    _ReadyWorkerCacheEntry(
                        spec=spec,
                        launch_digest=launch.digest,
                        container_name=metadata.container_name,
                        container_id=container.id,
                        host_port=host_port,
                        ssh_port=None if handle.ssh_endpoint is None else handle.ssh_endpoint.port,
                        ssh=ssh,
                        validated_at=timestamp,
                        workspace_mounts=workspace_mounts,
                        shared_directory_mounts=shared_directory_mounts,
                    ),
                )
            return handle

    def touch_worker(self, worker_key: str, *, now: float | None = None) -> WorkerHandle | None:
        """Refresh last-used metadata for one existing worker."""
        timestamp = time.time() if now is None else now
        with self._worker_locks.for_key(worker_key):
            paths = self._worker_paths(worker_key)
            metadata = self._load_metadata(paths, expected_worker_key=worker_key)
            if metadata is None:
                self._invalidate_ready_worker(worker_key)
                return None
            metadata.lifecycle = touch_worker_lifecycle(
                metadata.lifecycle,
                now=max(timestamp, metadata.lifecycle.last_used_at),
            )
            container = self._read_owned_container(metadata.worker_key)
            if not self._container_is_running(container):
                self._invalidate_ready_worker(worker_key)
            self._save_metadata(paths, metadata)
            return self._to_handle(metadata, container, now=timestamp, paths=paths)

    def get_worker(self, worker_key: str, *, now: float | None = None) -> WorkerHandle | None:
        """Read one worker without waiting for any other worker's startup."""
        timestamp = time.time() if now is None else now
        with self._worker_locks.for_key(worker_key):
            paths = self._worker_paths(worker_key)
            metadata = self._load_metadata(paths, expected_worker_key=worker_key)
            if metadata is None:
                return None
            container = self._read_owned_container(metadata.worker_key)
            return self._to_handle(metadata, container, now=timestamp, paths=paths)

    def list_workers(self, *, include_idle: bool = True, now: float | None = None) -> list[WorkerHandle]:
        """List workers known to this backend."""
        timestamp = time.time() if now is None else now
        handles: list[WorkerHandle] = []
        for paths in self._metadata_paths():
            metadata = self._load_metadata(paths)
            if metadata is None:
                continue
            with self._worker_locks.for_key(metadata.worker_key):
                metadata = self._load_metadata(paths)
                if metadata is None:
                    continue
                container = self._read_owned_container(metadata.worker_key)
                handles.append(self._to_handle(metadata, container, now=timestamp, paths=paths))
        return filter_and_sort_worker_handles(handles, include_idle)

    def cleanup_idle_workers(self, *, now: float | None = None) -> list[WorkerHandle]:
        """Stop idle containers while retaining worker-owned state, and remove expired subagent workers with theirs."""
        timestamp = time.time() if now is None else now
        cleaned: list[WorkerHandle] = []
        for paths in self._metadata_paths():
            metadata = self._load_metadata(paths)
            if metadata is None:
                continue
            with self._worker_locks.for_key(metadata.worker_key):
                metadata = self._load_metadata(paths)
                if metadata is None:
                    continue
                container = self._read_owned_container(metadata.worker_key)
                handle = self._to_handle(metadata, container, now=timestamp, paths=paths)
                idle_timed_out = timestamp - metadata.lifecycle.last_used_at >= self.idle_timeout_seconds
                expired_subagent_worker = subagent_worker_expired(handle, self.idle_timeout_seconds, now=timestamp)
                running = self._container_is_running(container)
                if not running:
                    self._invalidate_ready_worker(metadata.worker_key)
                if expired_subagent_worker and not running:
                    # A subagent's own worker serves no one once it expires: it is stopped first, then removed.
                    if retire_pinned_worker(self._retire_worker_locked, metadata.worker_key):
                        cleaned.append(handle)
                elif running and (handle.status == "idle" or expired_subagent_worker):
                    self._invalidate_ready_worker(metadata.worker_key)
                    self._stop_container(container)
                    metadata.lifecycle = mark_worker_idle(metadata.lifecycle)
                    self._save_metadata(paths, metadata)
                    cleaned.append(self._to_handle(metadata, container, now=timestamp, paths=paths))
                elif handle.status == "failed" and container is not None and idle_timed_out:
                    # A worker that failed and was never revived keeps its exited
                    # container so a quick retry can restart it. Once it is past the
                    # idle timeout it is abandoned, so reap the container to stop
                    # stale failures from accumulating; the failed metadata is kept
                    # and a later ensure recreates the container.
                    self._invalidate_ready_worker(metadata.worker_key)
                    self._stop_container(container)
                    self._remove_container(container)
        return filter_and_sort_worker_handles(cleaned, True)

    def retire_worker(self, worker_key: str) -> None:
        """Remove one exact Docker worker container and all backend-owned state."""
        with self._worker_locks.for_key(worker_key):
            self._retire_worker_locked(worker_key)

    def _retire_worker_locked(self, worker_key: str) -> None:
        worker_name = worker_dir_name(worker_key)
        try:
            with (
                open_worker_state_root(
                    self._workers_root,
                    workers_subpath=(),
                    worker_name=worker_name,
                ) as state,
                open_worker_state_root(
                    self._control_root,
                    workers_subpath=(),
                    worker_name=worker_name,
                    expected_worker_key=worker_key,
                    identity_path=("metadata", "worker.json"),
                    identity_field_path=("worker_key",),
                ) as control,
            ):
                if state.exists and not control.exists:
                    msg = (
                        f"Docker worker '{worker_log_id(worker_key)}' is missing the control identity metadata "
                        "required to retire its state root."
                    )
                    raise WorkerBackendError(msg)
                container_name = self._container_name_for_worker(worker_key)
                container = self._read_container(container_name)
                if container is not None and not self._container_ownership_matches(
                    container,
                    container_name=container_name,
                    worker_key=worker_key,
                ):
                    msg = f"Docker worker container does not match retirement key '{worker_log_id(worker_key)}'."
                    raise WorkerBackendError(msg)
                self._invalidate_ready_worker(worker_key)
                self._remove_container(container)
                if self._read_container(container_name) is not None:
                    msg = f"Docker worker '{worker_log_id(worker_key)}' still exists after retirement."
                    raise WorkerBackendError(msg)
                self._projection_manager.retire_worker_projection(worker_name)
                state.remove()
                control.remove()
        except (OSError, RecursionError, TypeError, ValueError) as exc:
            msg = f"Failed to retire Docker worker '{worker_log_id(worker_key)}': {exc}"
            raise WorkerBackendError(msg) from exc

    def record_failure(
        self,
        worker_key: str,
        failure_reason: str,
        *,
        now: float | None = None,
        startup_count: int | None = None,
        incarnation: str | None = None,
    ) -> WorkerHandle:
        """Persist a failed worker startup or execution state."""
        # A worker's record counts its starts for as long as its key exists, so the count tells them apart.
        del incarnation
        timestamp = time.time() if now is None else now
        with self._worker_locks.for_key(worker_key):
            paths = self._worker_paths(worker_key)
            metadata = self._load_metadata(
                paths,
                expected_worker_key=worker_key,
            ) or self._default_metadata(worker_key, timestamp)
            if startup_count is not None and metadata.lifecycle.startup_count != startup_count:
                # The request failed on a container this worker has since replaced.
                return self._to_handle(metadata, None, now=timestamp, paths=paths)
            return self._record_failure_locked(paths, metadata, failure_reason, now=timestamp)

    def _worker_paths(self, worker_key: str) -> _DockerWorkerPaths:
        return _docker_worker_paths(self._workers_root, worker_dir_name(worker_key))

    def _default_metadata(self, worker_key: str, now: float) -> _DockerWorkerMetadata:
        return _new_worker_metadata(worker_key, self._container_name_for_worker(worker_key), now)

    def _container_name_for_worker(self, worker_key: str) -> str:
        return _container_name_for_worker(
            worker_key,
            prefix=self.config.name_prefix,
            runtime_namespace=self._runtime_namespace,
        )

    def _sync_metadata_identity(self, metadata: _DockerWorkerMetadata) -> None:
        expected_container_name = self._container_name_for_worker(metadata.worker_key)
        if metadata.container_name != expected_container_name:
            # The recorded name is only a hint for reaping the container this
            # backend started for this worker key under an earlier naming config;
            # anything else answering to that name is left untouched.
            self._remove_container(
                self._read_owned_container_named(metadata.container_name, worker_key=metadata.worker_key),
            )
        metadata.worker_id = expected_container_name
        metadata.container_name = expected_container_name

    def _metadata_paths(self) -> list[_DockerWorkerPaths]:
        return list_worker_state_paths(
            self._control_root,
            state_paths_from_root=lambda control_root: _docker_worker_paths(self._workers_root, control_root.name),
        )

    def _load_metadata(
        self,
        paths: _DockerWorkerPaths,
        *,
        expected_worker_key: str | None = None,
    ) -> _DockerWorkerMetadata | None:
        """Load one control record, rejecting any record that is not this worker's.

        A record is only authoritative for the worker key it is filed under, so
        callers that already know their key bind the record to it and the
        discovery paths fall back to the control directory name.
        """
        metadata = load_worker_metadata(paths, metadata_type=_DockerWorkerMetadata)
        if metadata is None:
            return None
        if not isinstance(metadata.worker_key, str):
            return None
        if expected_worker_key is not None:
            return metadata if metadata.worker_key == expected_worker_key else None
        return metadata if worker_dir_name(metadata.worker_key) == paths.root.name else None

    def _save_metadata(self, paths: _DockerWorkerPaths, metadata: _DockerWorkerMetadata) -> None:
        save_worker_metadata(
            paths,
            metadata,
            ensure_root=True,
            lock=self._metadata_lock,
        )

    def _read_container(self, container_name: str, *, client: _DockerClient | None = None) -> _DockerContainer | None:
        try:
            return (self._client if client is None else client).containers.get(container_name)
        except self._docker_errors.NotFound:
            return None
        except self._docker_errors.DockerException as exc:
            msg = f"Failed to inspect Docker worker '{container_name}': {exc}"
            raise WorkerBackendError(msg) from exc

    def _container_ownership_matches(
        self,
        container: _DockerContainer,
        *,
        container_name: str,
        worker_key: str,
    ) -> bool:
        """Return whether this backend runtime owns one container for one worker key.

        ``containers.get`` resolves any name or id on the daemon, so ownership is
        proven from the labels this backend stamps on the containers it creates
        plus the worker key the container was started with. Anything else that
        answers to the same name is foreign and must never be started, stopped,
        removed or reused as this worker.
        """
        labels = container_config_labels(container)
        return (
            labels.get(LABEL_RUNTIME_NAMESPACE) == self._runtime_namespace
            and labels.get(LABEL_WORKER_ID) == container_name
            and self._container_worker_key(container) == worker_key
        )

    def _read_owned_container_named(self, container_name: str, *, worker_key: str) -> _DockerContainer | None:
        """Return one named container only when this backend owns it for ``worker_key``."""
        container = self._read_container(container_name)
        if container is None or not self._container_ownership_matches(
            container,
            container_name=container_name,
            worker_key=worker_key,
        ):
            return None
        return container

    def _read_owned_container(self, worker_key: str) -> _DockerContainer | None:
        """Return this backend's container for one worker key, treating foreign ones as absent."""
        return self._read_owned_container_named(
            self._container_name_for_worker(worker_key),
            worker_key=worker_key,
        )

    def _require_owned_container(self, worker_key: str) -> _DockerContainer | None:
        """Return this backend's container for one worker key, or fail on a foreign one.

        Lifecycle transitions recreate and remove containers, so a foreign
        container holding the derived name fails the request instead of being
        destroyed.
        """
        container_name = self._container_name_for_worker(worker_key)
        container = self._read_container(container_name)
        if container is not None and not self._container_ownership_matches(
            container,
            container_name=container_name,
            worker_key=worker_key,
        ):
            msg = (
                f"Docker container '{container_name}' is not owned by this MindRoom worker runtime. "
                f"Remove it manually before running worker '{worker_log_id(worker_key)}'."
            )
            raise WorkerBackendError(msg)
        return container

    def _worker_network_name(self) -> str:
        return f"{_container_name_prefix(self.config.name_prefix)}-net-{self._runtime_namespace}"

    def _worker_network_labels(self) -> dict[str, str]:
        return {
            LABEL_COMPONENT: "worker-network",
            LABEL_MANAGED_BY: "mindroom",
            LABEL_RUNTIME_NAMESPACE: self._runtime_namespace,
        }

    def _owns_worker_network(self, network: _DockerNetwork) -> bool:
        labels = network.attrs.get("Labels")
        return isinstance(labels, dict) and all(
            labels.get(name) == value for name, value in self._worker_network_labels().items()
        )

    def _read_worker_network(self, name: str) -> _DockerNetwork | None:
        try:
            return self._client.networks.get(name)
        except self._docker_errors.NotFound:
            return None

    def _ensure_worker_network(self) -> _DockerNetwork:
        """Reuse or create this runtime's bridge, with direct inter-container communication disabled."""
        name = self._worker_network_name()
        # Keep the firewall's interface name stable even when Docker assigns a new network ID.
        expected_options = {
            _WORKER_NETWORK_ICC_OPTION: "false",
            _WORKER_NETWORK_BRIDGE_NAME_OPTION: f"mr-{hashlib.sha256(name.encode()).hexdigest()[:12]}",
        }
        with self._network_lock:
            check_worker_readiness_cancelled()
            try:
                network = self._read_worker_network(name)
                if network is None:
                    try:
                        network = self._client.networks.create(
                            name,
                            driver="bridge",
                            options=expected_options,
                            labels=self._worker_network_labels(),
                        )
                    except self._docker_errors.DockerException:
                        # Another manager may have created it since the initial lookup.
                        check_worker_readiness_cancelled()
                        network = self._read_worker_network(name)
                        if network is None:
                            raise
            except self._docker_errors.DockerException as exc:
                msg = f"Failed to ensure Docker worker network '{name}': {exc}"
                raise WorkerBackendError(msg) from exc
            if not self._owns_worker_network(network):
                msg = f"Docker worker network '{name}' is not owned by this MindRoom worker runtime."
                raise WorkerBackendError(msg)
            options = network.attrs.get("Options")
            if (
                network.attrs.get("Driver") != "bridge"
                or not isinstance(options, dict)
                or any(options.get(option) != value for option, value in expected_options.items())
            ):
                expected = ", ".join(f"{option}={value}" for option, value in expected_options.items())
                msg = f"Docker worker network '{name}' must be a bridge with {expected}."
                raise WorkerBackendError(msg)
        return network

    def _container_uses_worker_network(self, container: _DockerContainer, network: _DockerNetwork) -> bool:
        settings = container.attrs.get("NetworkSettings")
        networks = settings.get("Networks") if isinstance(settings, dict) else None
        attachment = networks.get(self._worker_network_name()) if isinstance(networks, dict) else None
        return isinstance(attachment, dict) and attachment.get("NetworkID") == network.id

    def _worker_container_state(
        self,
        paths: _DockerWorkerPaths,
        *,
        spec: WorkerSpec,
        launch: WorkerLaunchConfig,
    ) -> _WorkerContainerState:
        """Evaluate once whether the worker's container was run with the launch rendered now.

        When the configured image is not local, the launch can be rendered from the container's own image to prove
        reuse, so an idle-stopped worker can restart without the registry. A stale launch still needs the configured
        image, pulled when it is not local.
        """
        container = self._require_owned_container(spec.worker_key)
        image_id = self._configured_image_id()
        if container is None:
            return _WorkerContainerState(container=None, current=False, image_id=image_id, mounts=[])
        mounts = self._worker_mounts(paths, spec=spec, launch=launch, materialize_projection=False)
        render_image_id = image_id or self._container_image_id(container)
        current = (
            mounts is not None
            and render_image_id is not None
            and container_config_labels(container).get(LABEL_LAUNCH_CONFIG_HASH)
            == self._render_launch(
                spec.worker_key,
                image_id=render_image_id,
                mounts=mounts,
                startup_manifest_hash=self._startup_manifest_hash(spec, launch),
                ssh=self._ssh_marked(spec, launch),
            ).launch_hash
        )
        return _WorkerContainerState(container=container, current=current, image_id=image_id, mounts=mounts or [])

    def _render_launch(
        self,
        worker_key: str,
        *,
        image_id: str,
        mounts: Sequence[tuple[Path, str, bool]],
        startup_manifest_hash: str,
        ssh: bool,
    ) -> _DockerLaunch:
        """Render the container launch, adding the SSH label and port only if marked."""
        container_name = self._container_name_for_worker(worker_key)
        labels = {
            LABEL_COMPONENT: "worker",
            LABEL_MANAGED_BY: "mindroom",
            LABEL_NAME: "mindroom-docker-worker",
            LABEL_WORKER_ID: container_name,
            LABEL_RUNTIME_NAMESPACE: self._runtime_namespace,
            LABEL_STORAGE_LAYOUT: LABEL_STORAGE_LAYOUT_VALUE,
            LABEL_STARTUP_MANIFEST_HASH: startup_manifest_hash,
            LABEL_IMAGE_REFERENCE: self.config.image,
            **self.config.extra_labels,
        }
        ports = {f"{self.config.worker_port}/tcp": (self.config.publish_host, None)}
        if ssh:
            labels[LABEL_TAILNET_SSH] = "true"
            ports[f"{WORKER_SSH_PORT}/tcp"] = (self.config.publish_host, None)
        arguments: dict[str, object] = {
            "command": _WORKER_COMMAND,
            "name": container_name,
            "detach": True,
            "environment": self._container_env(worker_key),
            "volumes": [
                f"{host_path}:{container_path}:{'ro' if read_only else 'rw'}"
                for host_path, container_path, read_only in mounts
            ],
            "ports": ports,
            "labels": labels,
            "user": self.config.user,
            "read_only": True,
            "tmpfs": _WORKER_TMPFS,
            "extra_hosts": _WORKER_EXTRA_HOSTS,
            "runtime": self.config.runtime,
            "network": self._worker_network_name(),
            "cap_drop": ["ALL"],
            "security_opt": (
                docker_worker_security_options()
                if self.config.security_policy == "computer"
                else docker_worker_default_security_options()
            ),
        }
        launch_hash = _launch_hash(image_id, arguments)
        labels[LABEL_LAUNCH_CONFIG_HASH] = launch_hash
        return _DockerLaunch(image=image_id, arguments=arguments, launch_hash=launch_hash)

    def _ensure_container(
        self,
        paths: _DockerWorkerPaths,
        *,
        spec: WorkerSpec,
        launch: WorkerLaunchConfig,
        state: _WorkerContainerState,
    ) -> _DockerContainer:
        paths.state.root.mkdir(parents=True, exist_ok=True)
        container = state.container
        if container is None or not state.current:
            self._remove_container(container)
            return self._create_container(paths, spec=spec, launch=launch, image_id=state.image_id)
        if not self._container_is_running(container):
            network = self._ensure_worker_network()
            if not self._container_uses_worker_network(container, network):
                # A pruned bridge is recreated with a new ID, but the stopped container still records the old one.
                image_id = state.image_id or self._container_image_id(container)
                self._remove_container(container)
                return self._create_container(paths, spec=spec, launch=launch, image_id=image_id)
            # Docker resolves every bind destination again on start, through whatever worker code left in its root.
            self._prepare_nested_storage_mount_targets(paths, (mount[1] for mount in state.mounts))
            try:
                self._start_container(container)
            except self._docker_errors.DockerException as exc:
                msg = f"Failed to start Docker worker '{worker_log_id(spec.worker_key)}': {exc}"
                raise WorkerBackendError(msg) from exc
        return self._published_container(container, worker_key=spec.worker_key)

    def _create_container(
        self,
        paths: _DockerWorkerPaths,
        *,
        spec: WorkerSpec,
        launch: WorkerLaunchConfig,
        image_id: str | None,
    ) -> _DockerContainer:
        """Write what a new container boots from, then run it from ``image_id``, or the configured image pulled now."""
        self._ensure_worker_network()
        if image_id is None:
            image_id = self._pull_configured_image()
        startup_manifest_hash = self._write_startup_manifest(paths, spec=spec, launch=launch)
        mounts = self._worker_mounts(paths, spec=spec, launch=launch, materialize_projection=True)
        assert mounts is not None, "a materialized config projection is ready"
        self._prepare_nested_storage_mount_targets(paths, (mount[1] for mount in mounts))
        rendered = self._render_launch(
            spec.worker_key,
            image_id=image_id,
            mounts=mounts,
            startup_manifest_hash=startup_manifest_hash,
            ssh=self._ssh_marked(spec, launch),
        )
        check_worker_readiness_cancelled()
        try:
            # run() silently retries ImageNotFound with an unbounded pull. The image was resolved above.
            container = self._client.containers.create(rendered.image, **rendered.arguments)
        except _docker_transport_errors() as exc:
            msg = "Docker did not confirm worker container creation."
            raise WorkerAllocationUncertainError(msg) from exc
        self._start_container(container)
        return self._published_container(container, worker_key=spec.worker_key)

    @staticmethod
    def _start_container(container: _DockerContainer) -> None:
        check_worker_readiness_cancelled()
        try:
            container.start()
        except _docker_transport_errors() as exc:
            msg = "Docker did not confirm worker container start."
            raise WorkerAllocationUncertainError(msg) from exc

    def _published_container(self, container: _DockerContainer, *, worker_key: str) -> _DockerContainer:
        self._reload_container(container)
        if self._container_host_port(container, self.config.worker_port) is None:
            msg = f"Docker worker '{worker_log_id(worker_key)}' is missing a published port."
            raise WorkerBackendError(msg)
        return container

    def _configured_image_id(self) -> str | None:
        """Return the local ID of the configured image, or None when the daemon has no such image."""
        try:
            image_id = run_cancellable_worker_probe(lambda: self._client.images.get(self.config.image).id)
        except self._docker_errors.DockerException:
            return None
        return image_id if isinstance(image_id, str) and image_id.strip() else None

    def _pull_configured_image(self) -> str:
        try:
            # The SDK pull has no request timeout. A late result only populates the Docker image cache.
            return run_cancellable_worker_probe(lambda: self._client.images.pull(self.config.image).id)
        except self._docker_errors.DockerException as exc:
            msg = f"Pulling '{self.config.image}' failed: {exc}"
            raise WorkerBackendError(msg) from exc

    def _relaunch_after_stale_image(
        self,
        paths: _DockerWorkerPaths,
        *,
        spec: WorkerSpec,
        launch: WorkerLaunchConfig,
        image_id: str | None,
        mismatch: WorkerProtocolMismatch,
    ) -> _DockerContainer:
        """Replace the worker once after a protocol mismatch, first pulling the configured image when it is older.

        A stale local image otherwise fails every worker start until someone
        pulls by hand, since tag references like ``:latest`` keep resolving to
        the local image. A newer worker needs a newer runtime, which no pull provides.
        """
        if not mismatch.worker_is_newer:
            try:
                image_id = self._pull_configured_image()
            except WorkerReadinessCancelledError:
                raise
            except WorkerBackendError as exc:
                msg = f"{mismatch.error} {exc}"
                raise WorkerBackendError(msg) from exc
        container = self._require_owned_container(spec.worker_key)
        self._stop_container(container)
        self._remove_container(container)
        return self._create_container(paths, spec=spec, launch=launch, image_id=image_id)

    def _reload_container(self, container: _DockerContainer) -> None:
        try:
            run_cancellable_worker_probe(container.reload)
        except self._docker_errors.DockerException as exc:
            msg = f"Failed to refresh Docker worker state: {exc}"
            raise WorkerBackendError(msg) from exc

    def _wait_for_ready(
        self,
        container: _DockerContainer,
        *,
        on_poll_tick: Callable[[], None] | None = None,
    ) -> None:
        """Poll the worker's health until it answers with this runtime's protocol, calling ``on_poll_tick`` per retry."""
        host_port = self._container_host_port(container, self.config.worker_port)
        assert host_port is not None, "callers pass a container whose published port was checked"

        endpoint_root = self._endpoint_root(host_port)
        healthz_url = f"{endpoint_root}/healthz"
        deadline = time.time() + self.config.ready_timeout_seconds
        with _open_health_http_client(timeout=min(5.0, self.config.ready_timeout_seconds)) as client:
            while True:
                check_worker_readiness_cancelled()
                self._reload_container(container)
                if not self._container_is_running(container):
                    msg = "Docker worker stopped before it became ready." + self._container_logs_excerpt(container)
                    raise WorkerBackendError(msg)

                try:
                    response = client.get(healthz_url)
                except httpx.HTTPError:
                    response = None

                if response is not None and 200 <= response.status_code < 300:
                    mismatch = ready_worker_protocol_mismatch(
                        response,
                        worker=f"Docker worker image '{self.config.image}'",
                    )
                    if mismatch is not None:
                        raise _WorkerImageIncompatibleError(mismatch)
                    return

                if time.time() >= deadline:
                    msg = (
                        f"Docker worker did not become ready within {self.config.ready_timeout_seconds:.0f}s."
                        + self._container_logs_excerpt(container)
                    )
                    raise WorkerStartTimeoutError(msg)
                if on_poll_tick is not None:
                    on_poll_tick()
                time.sleep(_READY_POLL_INTERVAL_SECONDS)

    def _record_failure_locked(
        self,
        paths: _DockerWorkerPaths,
        metadata: _DockerWorkerMetadata,
        failure_reason: str,
        *,
        now: float,
    ) -> WorkerHandle:
        self._invalidate_ready_worker(metadata.worker_key)
        container = self._read_owned_container(metadata.worker_key)
        self._stop_container(container)
        metadata.lifecycle = mark_worker_failed(metadata.lifecycle, now=now, failure_reason=failure_reason)
        self._save_metadata(paths, metadata)
        return self._to_handle(metadata, container, now=now, paths=paths)

    def _control_token(self, worker_key: str) -> str:
        return hmac.new(
            self.auth_token.encode(),
            f"docker-worker:{self._runtime_namespace}:{worker_key}".encode(),
            hashlib.sha256,
        ).hexdigest()

    def _container_env(self, worker_key: str) -> dict[str, str]:
        env = dedicated_worker_runner_env(self._worker_layout, worker_key=worker_key)
        if self.config.host_config_path is None:
            # Nothing is mounted at the config path without a host config, so only the startup manifest names it.
            del env["MINDROOM_CONFIG_PATH"]
        env["HOME"] = self._container_home_path(worker_key)
        env[_TOKEN_ENV_NAME] = self._control_token(worker_key)
        # Operator env never replaces a backend-owned variable or Kubernetes-only pod limit markers.
        extra_env = {k: v for k, v in self.config.extra_env.items() if k not in KUBERNETES_POD_LIMIT_ENV_NAMES}
        return {**extra_env, **env}

    def _write_startup_manifest(
        self,
        paths: _DockerWorkerPaths,
        *,
        spec: WorkerSpec,
        launch: WorkerLaunchConfig,
    ) -> str:
        """Persist primary validation state before creating one Docker worker, and return the manifest's hash."""
        return write_dedicated_worker_startup_manifest(
            paths.state.root,
            self._worker_runtime_paths(spec.worker_key),
            tool_validation_snapshot=launch.tool_validation_snapshot,
        )

    def _startup_manifest_hash(self, spec: WorkerSpec, launch: WorkerLaunchConfig) -> str:
        """Return the hash of the startup manifest a worker created now for ``spec`` would boot from."""
        return dedicated_worker_startup_manifest_hash(
            self._worker_runtime_paths(spec.worker_key),
            tool_validation_snapshot=launch.tool_validation_snapshot,
        )

    def _container_worker_key(self, container: _DockerContainer) -> str | None:
        """Return the worker key one container was started with, taking the last entry when it repeats."""
        config = container.attrs.get("Config")
        if not isinstance(config, dict):
            return None
        raw_env = cast("dict[str, object]", config).get("Env")
        if not isinstance(raw_env, list):
            return None
        prefix = f"{_DEDICATED_WORKER_KEY_ENV}="
        worker_key = None
        for item in raw_env:
            if isinstance(item, str) and item.startswith(prefix):
                worker_key = item.removeprefix(prefix)
        return worker_key

    def _worker_runtime_paths(self, worker_key: str) -> RuntimePaths:
        validate_dedicated_worker_extra_env(
            self.config.extra_env,
            backend_name="Docker",
            # The primary's secret-path variables, whose worker-side values operator env must not replace.
            extra_reserved_names=secret_path_env_names(self._runtime_paths),
        )
        return dedicated_worker_startup_runtime_paths(
            self._worker_layout,
            worker_key=worker_key,
            process_env={**self._runtime_paths.process_env, **self.config.extra_env},
            env_file_values=self._runtime_paths.env_file_values,
        )

    def _container_home_path(self, worker_key: str) -> str:
        agent_name = worker_key_agent_name(worker_key)
        if agent_name is None:
            return self.config.storage_mount_path
        if resolved_worker_key_scope(worker_key) == "user_agent":
            # Private workspaces can be renamed in config, so the request
            # preparation layer remains the source of truth for the command cwd.
            return self.config.storage_mount_path
        return str(Path(self.config.storage_mount_path) / "agents" / agent_name / "workspace")

    def _worker_root_mount_specs(self, paths: LocalWorkerStatePaths) -> list[tuple[Path, str, bool]]:
        """Return the worker-root binds, keeping primary-written directories read-only.

        The worker root is writable so tools can persist state, but the primary keeps
        mirroring credentials into ``.shared_credentials`` on every ensure and writes the
        startup manifest the runner boots from into ``.runtime``. Mounting those
        directories read-only stops worker code from rewriting them or replacing them
        with links elsewhere.
        """
        storage_mount_path = Path(self.config.storage_mount_path)
        return [
            (paths.root, self.config.storage_mount_path, False),
            (
                paths.root / WORKER_SHARED_CREDENTIALS_DIRNAME,
                f"{self.config.storage_mount_path}/{WORKER_SHARED_CREDENTIALS_DIRNAME}",
                True,
            ),
            (
                sandbox_startup_manifest_path(paths.root).parent,
                str(sandbox_startup_manifest_path(storage_mount_path).parent),
                True,
            ),
        ]

    def _worker_mounts(
        self,
        paths: _DockerWorkerPaths,
        *,
        spec: WorkerSpec,
        launch: WorkerLaunchConfig,
        materialize_projection: bool,
    ) -> list[tuple[Path, str, bool]] | None:
        """Return a worker's bind mounts in container order, or None while its config projection is not written."""
        storage_mounts = self._scoped_storage_mount_specs(spec, launch)
        config_mounts, projection = self._projection_manager.config_mount_specs(
            paths.state,
            launch=launch,
            worker_key=spec.worker_key,
            materialize_projection=materialize_projection,
            storage_mounts=storage_mounts,
        )
        if projection is not None and not projection.ready:
            return None
        return [*self._worker_root_mount_specs(paths.state), *storage_mounts, *config_mounts]

    def _prepare_nested_storage_mount_targets(
        self,
        paths: _DockerWorkerPaths,
        container_paths: Iterable[str],
    ) -> None:
        """Create nested bind targets as real directories, so the daemon neither creates them as root nor follows a link."""
        storage_root = PurePosixPath(self.config.storage_mount_path)
        for raw_container_path in container_paths:
            container_path = PurePosixPath(raw_container_path)
            if container_path == storage_root or storage_root not in container_path.parents:
                continue
            relative_path = container_path.relative_to(storage_root)
            if ".." in relative_path.parts:
                msg = f"Docker worker mount target escapes the worker storage root: {container_path}"
                raise WorkerBackendError(msg)
            # The worker root is worker-writable, so the walk never follows a planted link.
            try:
                with open_directory_within_root(paths.state.root, Path(*relative_path.parts), create=True):
                    pass
            except OSError as exc:
                msg = f"Docker worker mount target must be a real directory: {paths.state.root / relative_path}"
                raise WorkerBackendError(msg) from exc

    def _ssh_marked(self, spec: WorkerSpec, launch: WorkerLaunchConfig) -> bool:
        # Publish sshd only on a literal, non-wildcard address.
        try:
            address = ipaddress.ip_address(self.config.publish_host)
        except ValueError:
            return False
        return not address.is_unspecified and tailnet_ssh_marked(spec.worker_key, launch, spec.state_scope_worker_key)

    def _plan_workspace_mounts(
        self,
        spec: WorkerSpec,
        launch: WorkerLaunchConfig,
        *,
        create_shared: bool,
    ) -> tuple[ScopedWorkspaceMount, ...]:
        return plan_scoped_workspace_mounts(
            worker_key=resolve_state_scope_worker_key(spec.worker_key, spec.state_scope_worker_key),
            local_shared_storage_root=self._storage_root,
            worker_visible_shared_storage_root=Path(self.config.storage_mount_path),
            private_agent_names=spec.private_agent_names,
            resolved_agent_policies=launch.agent_policies,
            create_shared=create_shared,
        )

    def _plan_shared_directory_mounts(
        self,
        spec: WorkerSpec,
        launch: WorkerLaunchConfig,
    ) -> tuple[SharedDirectoryMount, ...]:
        return plan_shared_directory_mounts(
            worker_key=resolve_state_scope_worker_key(spec.worker_key, spec.state_scope_worker_key),
            runtime_paths=self._runtime_paths,
            worker_visible_shared_storage_root=Path(self.config.storage_mount_path),
            resolved_agent_policies=launch.agent_policies,
        )

    def _scoped_storage_mount_specs(self, spec: WorkerSpec, launch: WorkerLaunchConfig) -> list[tuple[Path, str, bool]]:
        mount_specs = [
            (mount.local_path, str(mount.worker_visible_path), mount.read_only)
            for mount in self._plan_workspace_mounts(spec, launch, create_shared=False)
        ]
        mount_specs.extend(
            (mount.local_path, str(mount.worker_visible_path), mount.read_only)
            for mount in self._plan_shared_directory_mounts(spec, launch)
        )
        validate_unique_worker_visible_paths(
            (container_path for _host_path, container_path, _read_only in mount_specs),
            worker_key=spec.worker_key,
            duplicate_label="Docker mount",
        )
        return mount_specs

    def _reuse_cached_ready_worker(
        self,
        spec: WorkerSpec,
        launch: WorkerLaunchConfig,
        *,
        now: float,
        paths: _DockerWorkerPaths,
    ) -> WorkerHandle | None:
        entry = self._cached_ready_worker(spec.worker_key, spec=spec, launch=launch, now=now)
        if entry is None:
            return None
        try:
            state_scope_worker_key = resolve_state_scope_worker_key(spec.worker_key, spec.state_scope_worker_key)
            recheck_workspace_mounts = (
                not entry.workspace_mounts or resolved_worker_key_scope(state_scope_worker_key) == "user"
            )
            if recheck_workspace_mounts and entry.workspace_mounts != self._plan_workspace_mounts(
                spec,
                launch,
                create_shared=False,
            ):
                self._invalidate_ready_worker(spec.worker_key)
                return None
            shared_directory_mounts = self._plan_shared_directory_mounts(spec, launch)
            if entry.shared_directory_mounts != shared_directory_mounts or entry.ssh != self._ssh_marked(spec, launch):
                self._invalidate_ready_worker(spec.worker_key)
                return None
            container = self._read_container(entry.container_name)
            live_ssh_port = (
                self._container_host_port(container, WORKER_SSH_PORT)
                if container is not None and container_config_labels(container).get(LABEL_TAILNET_SSH) == "true"
                else None
            )
            if (
                container is None
                or container.id != entry.container_id
                or not self._container_is_running(container)
                or self._container_host_port(container, self.config.worker_port) != entry.host_port
                or live_ssh_port != entry.ssh_port
            ):
                self._invalidate_ready_worker(spec.worker_key)
                return None
            metadata = self._load_metadata(paths, expected_worker_key=spec.worker_key)
            if (
                metadata is None
                or metadata.lifecycle.status != "ready"
                or now - metadata.lifecycle.last_used_at >= self.idle_timeout_seconds
            ):
                self._invalidate_ready_worker(spec.worker_key)
                return None
        except Exception:
            self._invalidate_ready_worker(spec.worker_key)
            raise
        try:
            sync_shared_credentials_to_worker(
                spec.worker_key,
                allowed_services=mirrored_credential_services(spec, launch),
                credentials_manager=self._credentials_manager,
            )
        except Exception as exc:
            self._invalidate_ready_worker(spec.worker_key)
            failure_reason = str(exc)
            self._record_failure_locked(paths, metadata, failure_reason, now=now)
            if isinstance(exc, WorkerBackendError):
                raise
            raise WorkerBackendError(failure_reason) from exc
        metadata.lifecycle = mark_worker_ready(metadata.lifecycle, now=max(now, metadata.lifecycle.last_used_at))
        try:
            self._save_metadata(paths, metadata)
        except Exception:
            self._invalidate_ready_worker(spec.worker_key)
            raise
        return self._to_handle(metadata, container, now=now, paths=paths)

    def _store_ready_worker(self, entry: _ReadyWorkerCacheEntry) -> None:
        with self._ready_workers_lock:
            self._ready_workers[entry.spec.worker_key] = entry

    def _invalidate_ready_worker(self, worker_key: str) -> None:
        with self._ready_workers_lock:
            self._ready_workers.pop(worker_key, None)

    def _cached_ready_worker(
        self,
        worker_key: str,
        *,
        spec: WorkerSpec,
        launch: WorkerLaunchConfig,
        now: float,
    ) -> _ReadyWorkerCacheEntry | None:
        with self._ready_workers_lock:
            entry = self._ready_workers.get(worker_key)
            if entry is None:
                return None
            if (
                entry.spec != spec
                or entry.launch_digest != launch.digest
                or now - entry.validated_at >= _READY_WORKER_REVALIDATE_SECONDS
            ):
                self._ready_workers.pop(worker_key, None)
                return None
            return entry

    def _container_image_id(self, container: _DockerContainer) -> str | None:
        image_id = container.attrs.get("Image")
        return image_id if isinstance(image_id, str) and image_id.strip() else None

    def _container_logs_excerpt(self, container: _DockerContainer) -> str:
        """Return a short tail of a worker container's logs for failure diagnostics.

        A worker that exits during startup (for example because its projected
        config fails validation) only records the cause in its own logs, so the
        backend surfaces that tail in the raised error instead of forcing
        operators to inspect the container by hand.
        """
        try:
            raw_logs = container.logs(tail=50)
        except self._docker_errors.DockerException:
            return ""
        raw_text = raw_logs.decode("utf-8", errors="replace") if isinstance(raw_logs, bytes) else str(raw_logs)
        text = redact_sensitive_text(raw_text.strip(), max_length=_CONTAINER_LOG_EXCERPT_MAX_CHARS)
        if not text:
            return ""
        return f"\nRecent worker container logs:\n{text}"

    def _container_is_running(self, container: _DockerContainer | None) -> bool:
        return container is not None and container.status == "running"

    def _container_host_port(self, container: _DockerContainer | None, container_port: int) -> int | None:
        """Return the host port bound to one of the container's TCP ports, or None when it is not published."""
        if container is None:
            return None
        network_settings = container.attrs.get("NetworkSettings")
        ports = cast("dict[str, object]", network_settings).get("Ports") if isinstance(network_settings, dict) else None
        bindings = cast("dict[str, object]", ports).get(f"{container_port}/tcp") if isinstance(ports, dict) else None
        first_binding = bindings[0] if isinstance(bindings, list) and bindings else None
        raw_host_port = (
            cast("dict[str, object]", first_binding).get("HostPort") if isinstance(first_binding, dict) else None
        )
        if not isinstance(raw_host_port, str):
            return None
        try:
            return int(raw_host_port)
        except ValueError:
            return None

    def _stop_container(self, container: _DockerContainer | None) -> None:
        if container is None or not self._container_is_running(container):
            return
        try:
            container.stop(timeout=10)
            container.reload()
        except self._docker_errors.DockerException as exc:
            msg = f"Failed to stop Docker worker: {exc}"
            raise WorkerBackendError(msg) from exc

    def _remove_container(self, container: _DockerContainer | None) -> None:
        if container is None:
            return
        try:
            container.remove(force=True)
        except self._docker_errors.NotFound:
            return
        except self._docker_errors.DockerException as exc:
            msg = f"Failed to remove Docker worker: {exc}"
            raise WorkerBackendError(msg) from exc

    def _endpoint_root(self, host_port: int) -> str:
        return f"http://{self.config.endpoint_host}:{host_port}"

    def _effective_status(
        self,
        metadata: _DockerWorkerMetadata,
        container: _DockerContainer | None,
        *,
        now: float,
    ) -> WorkerStatus:
        lifecycle = metadata.lifecycle
        if lifecycle.status in ("failed", "starting"):
            return lifecycle.status
        if not self._container_is_running(container) or now - lifecycle.last_used_at >= self.idle_timeout_seconds:
            return "idle"
        return "ready"

    def _to_handle(
        self,
        metadata: _DockerWorkerMetadata,
        container: _DockerContainer | None,
        *,
        now: float,
        paths: _DockerWorkerPaths,
    ) -> WorkerHandle:
        # Only a running container publishes a port, so any other worker has no endpoint.
        running = container if self._container_is_running(container) else None
        host_port = self._container_host_port(running, self.config.worker_port)
        endpoint = "" if host_port is None else f"{self._endpoint_root(host_port)}{SANDBOX_RUNNER_API_ROOT}/execute"
        # The label is the launch's decision; a 2222 binding on a container without it is not an SSH endpoint.
        ssh_port = (
            self._container_host_port(running, WORKER_SSH_PORT)
            if running is not None and container_config_labels(running).get(LABEL_TAILNET_SSH) == "true"
            else None
        )
        ssh_host = self.config.endpoint_host.strip("[]")
        return worker_handle(
            worker_id=metadata.worker_id,
            worker_key=metadata.worker_key,
            lifecycle=metadata.lifecycle,
            endpoint=endpoint,
            auth_token=self._control_token(metadata.worker_key),
            status=self._effective_status(metadata, container, now=now),
            backend_name=self.backend_name,
            debug_metadata={
                "container_name": metadata.container_name,
                "container_id": "" if container is None else container.id,
                "host_port": str(host_port or ""),
                "state_root": str(paths.state.root),
                "api_root": endpoint.removesuffix("/execute").rstrip("/"),
            },
            ssh_endpoint=None
            if ssh_port is None
            else WorkerSshEndpoint(ssh_host, ssh_port, paths.state.root / ".runtime" / "ssh"),
        )
