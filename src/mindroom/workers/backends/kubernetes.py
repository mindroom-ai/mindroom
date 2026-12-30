"""Kubernetes-backed worker backend for the primary MindRoom runtime."""

from __future__ import annotations

import hmac
import math
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Literal, cast

from mindroom.config.worker_backend import WorkerBackendError, WorkerBackendKind
from mindroom.credentials.manager import get_runtime_credentials_manager, sync_shared_credentials_to_worker
from mindroom.logging_config import get_logger
from mindroom.path_confinement import open_directory_within_root
from mindroom.runtime_env_policy import SANDBOX_RUNTIME_ENV_BY_KEY
from mindroom.tool_system.worker_routing import (
    named_worker_key,
    pinned_worker_kind,
    pinned_worker_state_scope_key,
    resolved_worker_key_scope,
    subagent_worker_key,
    worker_dir_name,
    worker_id_for_key,
    worker_log_id,
)
from mindroom.workers.backend import (
    AuxiliaryWorkerTouchError,
    effective_idle_status,
    filter_and_sort_worker_handles,
    mirrored_credential_services,
)
from mindroom.workers.backends._dedicated_worker_common import (
    ScopedWorkspaceMount,
    SharedDirectoryMount,
    idle_pinned_worker_expired,
    resolve_state_scope_worker_key,
    retire_pinned_worker,
    stable_json_digest,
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
from mindroom.workers.compatibility import ready_worker_protocol_mismatch
from mindroom.workers.models import (
    LABEL_TAILNET_SSH,
    LABEL_WORKER_SANDBOX,
    SANDBOX_RUNNER_API_ROOT,
    WORKER_SSH_PORT,
    ConfiguredWorkerBackend,
    ProgressSink,
    ScriptResourceProfile,
    ScriptResourceProfileName,
    ScriptResourceProfiles,
    WorkerHandle,
    WorkerLaunchConfig,
    WorkerMaintenanceResult,
    WorkerSandboxConfig,
    WorkerSpec,
    WorkerSshEndpoint,
    WorkerStatus,
)
from mindroom.workers.progress import WorkerStartReporter, WorkerWarmupProgress
from mindroom.workers.worker_retirement import (
    open_worker_state_root,
    read_worker_identity,
    require_worker_identity,
    worker_state_directories,
)

from . import kubernetes_resources as resources
from .kubernetes_config import (
    SCRATCH_WORKER_LABEL,
    KubernetesWorkerBackendConfig,
    kubernetes_backend_cleanup_signature,
    kubernetes_backend_config_signature,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    import httpx

    from mindroom.constants import RuntimePaths
    from mindroom.workers.models import WorkerEnvironment

__all__ = [
    "check_kubernetes_workers_absent_for_storage_upgrade",
    "configure_kubernetes_worker_backend",
]

_READY_WORKER_REVALIDATE_SECONDS = 300.0
_NAMED_WORKER_REQUEST_TIMEOUT_SECONDS = 5.0
# When this process started. No reply can reach a named worker an earlier process created, because its key holds a
# digest only that process's memory could produce.
_PROCESS_STARTED_AT = time.time()
# How long a worker directory must have had no Deployment before it counts as left behind by a failed removal.
_ORPHANED_STATE_GRACE_SECONDS = 300.0
# Where a worker's startup manifest names the worker key its files belong to.
_STATE_IDENTITY_PATH = (".runtime", "startup_manifest.json")
_STATE_IDENTITY_FIELD_PATH = ("runtime_paths", "process_env", SANDBOX_RUNTIME_ENV_BY_KEY["dedicated_worker_key"])
_PULL_POLICY_DOCS_URL = "https://docs.mindroom.chat/deployment/kubernetes/#worker-settings"
_SETUP_POLL_INTERVAL_SECONDS = 1.0
_SETUP_HEALTH_TIMEOUT_SECONDS = 5.0
_CACHED_IMAGE_HINT = (
    "A replacement pod reported the same protocol, so with a mutable tag such as ':latest' its node may still "
    f"hold an older copy: use this release's tag or set the worker image pull policy to Always ({_PULL_POLICY_DOCS_URL})."
)
_RESTART_RUNTIME_HINT = (
    "For example, when this runtime's pod runs the same mutable tag such as ':latest' and pulls it on every start, "
    "restarting the pod picks up the worker's release."
)

_SCRATCH_KEY_PATTERN = re.compile(r"v1:scratch:user_agent:[0-9a-f]{64}:(?:named|subagent)=[0-9a-f]{32}:scratch")

logger = get_logger(__name__)


def _reported_setup(health: httpx.Response) -> object:
    """Return the state of its eager setup that a worker's health answer reports, or None when it reports none."""
    try:
        payload = health.json()
    except ValueError:
        return None
    return payload.get("setup") if isinstance(payload, dict) else None


def _reconcile_worker_image(annotations: dict[str, str], sandbox: WorkerSandboxConfig | None) -> str | None:
    """Read the persisted image override only for empty isolated scratch."""
    return annotations.get(resources.ANNOTATION_WORKER_IMAGE) if sandbox == WorkerSandboxConfig() else None


def _scratch_worker_key(root_token: str | None, worker_key: str) -> str:
    """Project a pinned key to a scoped, opaque runner key that can also be discovered without a reverse map."""
    if _SCRATCH_KEY_PATTERN.fullmatch(worker_key) is not None:
        return worker_key
    kind = pinned_worker_kind(worker_key)
    scope = pinned_worker_state_scope_key(worker_key)
    if scope is None or kind not in {"named", "subagent"} or resolved_worker_key_scope(scope) != "user_agent":
        msg = "Off-cluster Kubernetes requires a named or dedicated user_agent worker."
        raise WorkerBackendError(msg)
    if not root_token:
        msg = "A worker auth token is required for off-cluster Kubernetes workers."
        raise WorkerBackendError(msg)
    secret = root_token.encode()
    owner = hmac.digest(secret, b"mindroom/scratch-scope/v1\0" + scope.encode(), "sha256").hex()
    pin = hmac.digest(secret, b"mindroom/scratch-worker/v1\0" + worker_key.encode(), "sha256")[:16].hex()
    pin_key = named_worker_key if kind == "named" else subagent_worker_key
    return pin_key(f"v1:scratch:user_agent:{owner}:scratch", pin)


@contextmanager
def _named_worker_admission_read() -> Iterator[float]:
    from urllib3 import exceptions  # noqa: PLC0415 - Keep the optional Kubernetes transport off the import path.

    try:
        yield _NAMED_WORKER_REQUEST_TIMEOUT_SECONDS
    except (TimeoutError, exceptions.TimeoutError, exceptions.MaxRetryError) as exc:
        msg = f"Kubernetes Deployment read failed during named worker admission: {exc}"
        raise WorkerBackendError(msg) from exc


@dataclass(frozen=True, slots=True)
class _ReadyWorkerCacheEntry:
    spec: WorkerSpec
    # The applied launch the worker was provisioned from; another one means the worker must be re-applied.
    launch_digest: str
    worker_id: str
    # The UID of the worker's Deployment, which a failure names so that it never stops the worker's replacement.
    incarnation: str | None
    state_subpath: str
    # Whether the Deployment carried the tailnet SSH mark when cached, so a cached handle keeps its SSH endpoint.
    ssh: bool
    # The worker's lifecycle when cached, so a cached touch returns its full handle without reading the Deployment.
    lifecycle: WorkerLifecycleState
    validated_at: float
    workspace_mounts: tuple[ScopedWorkspaceMount, ...]
    shared_directory_mounts: tuple[SharedDirectoryMount, ...]


def check_kubernetes_workers_absent_for_storage_upgrade(
    runtime_paths: RuntimePaths,
    *,
    timeout_seconds: float,
) -> None:
    """Verify Kubernetes worker absence without constructing a worker backend."""
    resources.standalone_resource_manager(runtime_paths).check_workers_absent_for_storage_upgrade(
        timeout_seconds=timeout_seconds,
    )


def configure_kubernetes_worker_backend(
    runtime_paths: RuntimePaths,
    *,
    auth_token: str | None,
    storage_root: Path,
    auxiliary_scratch: bool = False,
) -> ConfiguredWorkerBackend:
    """Read the Kubernetes backend's settings once: the manager they identify, the workers it owns, and its build."""
    config = KubernetesWorkerBackendConfig.from_runtime(runtime_paths)
    storage_root = storage_root.expanduser().resolve()

    def build(current_launch: Callable[[], WorkerLaunchConfig]) -> _KubernetesWorkerBackend:
        manager = _KubernetesWorkerBackend(
            runtime_paths=runtime_paths,
            config=config,
            auth_token=auth_token,
            storage_root=storage_root,
            current_launch=current_launch,
            maintenance_request_timeout=_NAMED_WORKER_REQUEST_TIMEOUT_SECONDS if auxiliary_scratch else None,
        )
        if auxiliary_scratch:
            # This lane is never part of Docker startup; fence legacy mounts before publishing it on first use.
            from mindroom.workers.backends.legacy_state_root_mounts import (  # noqa: PLC0415
                retire_kubernetes_state_root_worker_mounts,
            )

            retire_kubernetes_state_root_worker_mounts(manager._resources)
        return manager

    return ConfiguredWorkerBackend(
        signature=kubernetes_backend_config_signature(
            config,
            runtime_paths,
            auth_token=auth_token,
            storage_root=storage_root,
        ),
        cleanup_signature=kubernetes_backend_cleanup_signature(config, runtime_paths, storage_root=storage_root),
        build=build,
    )


class _KubernetesWorkerBackend:
    """Kubernetes-backed worker provider for dedicated worker pods."""

    backend_name = WorkerBackendKind.KUBERNETES.value
    cleanup_locator: str | None = None

    def script_resource_profiles(self) -> ScriptResourceProfiles:
        """Return the fixed profile names and exact configured quantities, which config loading validated."""
        return ScriptResourceProfiles(
            default_profile=cast("ScriptResourceProfileName", self.config.default_script_resource_profile),
            profiles={
                cast("ScriptResourceProfileName", name): ScriptResourceProfile(
                    requests=dict(profile["requests"]),
                    limits=dict(profile["limits"]),
                )
                for name, profile in self.config.script_resource_profiles.items()
            },
        )

    def script_resource_recovery_authority(self, resource_profile: str | None) -> dict[str, object]:
        """Return current pod resources for one run's persisted profile."""
        requests, limits = self.config.resources_for_profile(resource_profile)
        return {
            "profile": resource_profile,
            "requests": requests,
            "limits": limits,
        }

    def script_recovery_signature(self) -> str:
        """Identify the worker authority that must stay fixed while an old image finishes a run."""
        return stable_json_digest(self._script_recovery_payload())

    def _script_recovery_payload(self) -> dict[str, object]:
        config = asdict(self.config)
        config.pop("image")
        config.pop("image_pull_policy")
        config.pop("image_pull_secrets")
        config.pop("default_script_resource_profile")
        config.pop("script_resource_profiles")
        config.pop("resource_requests")
        config.pop("resource_limits")
        config.pop("tmp_size_limit")
        config.pop("ephemeral_storage_request")
        config.pop("user_resources")
        config.pop("named_worker_idle_timeout_seconds")
        config.pop("named_worker_max_age_seconds")
        config.pop("named_workers_max")
        # The primary's own wait, which no worker depends on.
        config.pop("setup_timeout_seconds")
        # The SSH release ID only labels interactive workers, not script worker authority.
        config.pop("tailnet_ssh_release_id")
        # The sandbox mount admission policy does not affect script workers.
        config.pop("runtime_class_preserves_inodes")
        if not config["scratch_url_template"]:
            config.pop("scratch_url_template")
        return {
            "config": config,
            "owner": self.cleanup_locator,
            "auth_token": self.auth_token,
            "storage_root": str(self.storage_root),
        }

    def __init__(
        self,
        *,
        runtime_paths: RuntimePaths,
        config: KubernetesWorkerBackendConfig,
        auth_token: str | None,
        storage_root: Path,
        current_launch: Callable[[], WorkerLaunchConfig],
        maintenance_request_timeout: float | None = None,
    ) -> None:
        self.runtime_paths = runtime_paths
        self._current_launch = current_launch
        self._maintenance_request_timeout = maintenance_request_timeout
        self.config = config
        self.auth_token = auth_token
        self.storage_root = storage_root.expanduser().resolve()
        self.idle_timeout_seconds = config.idle_timeout_seconds
        # A fresh worker waits for pod readiness and then for a health reply through its Service.
        self.startup_timeout_seconds = 2.0 * config.ready_timeout_seconds
        self.named_workers_max = config.named_workers_max
        self._process_started_at = _PROCESS_STARTED_AT
        self._resources = resources.KubernetesResourceManager(
            runtime_paths=runtime_paths,
            config=config,
            auth_token=auth_token,
            storage_root=self.storage_root,
        )
        self._worker_locks = WorkerLocks()
        self._progress = WorkerWarmupProgress(self.backend_name)
        self._ready_workers: dict[str, _ReadyWorkerCacheEntry] = {}
        self._ready_workers_lock = threading.Lock()
        self._ephemeral_admission_lock = threading.Lock()
        self._starting_ephemeral_workers: set[str] = set()
        # The setup wait of each worker's latest start, which the tool callers of that worker share.
        self._setup_waits: dict[str, tuple[threading.Lock, list[tuple[str, WorkerStartReporter, httpx.Response]]]] = {}
        # When each worker directory was first seen without a Deployment, infinity for one no pass removes.
        self._stateless_since: dict[str, float] = {}

    def shutdown(self) -> None:
        """Kubernetes workers are persistent; manager replacement leaves them running."""
        with self._ready_workers_lock:
            self._ready_workers.clear()

    def ensure_worker(
        self,
        spec: WorkerSpec,
        *,
        now: float | None = None,
        progress_sink: ProgressSink | None = None,
    ) -> WorkerHandle:
        """Resolve or start the worker backing the given worker key, from the launch applied when its lock is held."""
        if spec.environment is not None and spec.sandbox != WorkerSandboxConfig():
            msg = "An alternate worker image requires empty isolated scratch."
            raise WorkerBackendError(msg)
        local_key = spec.worker_key
        resource_scope_worker_key = None
        if self.config.scratch_only:
            if spec.sandbox != WorkerSandboxConfig():
                msg = "Off-cluster Kubernetes requires a named or dedicated user_agent worker in empty scratch."
                raise WorkerBackendError(msg)
            resource_scope_worker_key = resolve_state_scope_worker_key(local_key, spec.state_scope_worker_key)
            spec = WorkerSpec(
                self._backend_key(local_key),
                resource_profile=spec.resource_profile,
                sandbox=spec.sandbox,
                environment=spec.environment,
                wait_for_setup=spec.wait_for_setup,
                mirror_grantable_credentials=False,
            )
        # A caller waiting behind another's start of this worker is sent that start's progress.
        with self._progress.subscribed(spec.worker_key, progress_sink):
            with self._worker_locks.for_key(spec.worker_key):
                launch = self._current_launch()
                timestamp = time.time() if now is None else now
                handle = self._reuse_cached_ready_worker(spec, launch, now=timestamp)
                if handle is None:
                    handle = self._provision_worker_locked(
                        spec,
                        launch,
                        timestamp=timestamp,
                        resource_scope_worker_key=resource_scope_worker_key,
                    )
            # Outside the worker's lock, so a caller that only shows the worker goes on while tool callers wait here.
            if spec.wait_for_setup and (setup := self._setup_waits.get(spec.worker_key)) is not None:
                started_at = time.monotonic()
                lock, due = setup
                with lock:  # The first tool caller waits for the setup; a later one waits here until that ended.
                    try:
                        if due:
                            self._wait_for_worker_setup(*due.pop())
                    finally:
                        handle = self._end_setup_wait(spec.worker_key, setup, time.monotonic() - started_at) or handle
            return self._local_handle(handle, local_key)

    def _end_setup_wait(self, worker_key: str, setup: object, waited_seconds: float) -> WorkerHandle | None:
        """Record a worker as used now that its setup wait hands it to a caller, then forget the wait."""
        try:
            return self.touch_worker(worker_key) if waited_seconds >= _SETUP_POLL_INTERVAL_SECONDS else None
        except Exception as exc:
            # A start records no use after the worker is ready, so whatever keeps this one unwritten changes nothing.
            logger.warning("Worker %s was not recorded as used after its setup: %s", worker_log_id(worker_key), exc)
            return None
        finally:
            with self._worker_locks.for_key(worker_key):  # Where a start publishes its wait, so a newer one stays.
                if self._setup_waits.get(worker_key) is setup:
                    del self._setup_waits[worker_key]

    def _provision_worker_locked(  # noqa: C901, PLR0912, PLR0915
        self,
        spec: WorkerSpec,
        launch: WorkerLaunchConfig,
        *,
        timestamp: float,
        resource_scope_worker_key: str | None,
    ) -> WorkerHandle:
        """Apply the worker's resources and wait until it is ready and speaks this runtime's protocol."""
        worker_key = spec.worker_key
        worker_id = self._worker_id(worker_key)
        state_subpath = self._state_subpath(worker_key)
        existing = self._resources.read_deployment(worker_id)
        if existing is not None and self.config.scratch_only:
            self._require_scratch_identity(existing, worker_key)
            if existing.metadata.deletion_timestamp is not None:
                msg = "Off-cluster scratch worker is being removed; retry with a new worker."
                raise WorkerBackendError(msg)
        if existing is not None and int(existing.spec.replicas or 0) == 0 and pinned_worker_kind(worker_key) == "named":
            # A stopped named worker is never restarted: the reply that names it gets an empty one with its full
            # lifetime, where a restart would keep the old one's age and files.
            self._retire_worker_locked(worker_key)
            existing = None
        ephemeral_pod = pinned_worker_kind(worker_key) == "named" or (
            spec.sandbox is not None and pinned_worker_kind(worker_key) == "subagent"
        )
        admitted_ephemeral = False
        current_handle = self._handle_from_deployment(existing, now=timestamp) if existing is not None else None
        should_restart = current_handle is None or current_handle.status in {"idle", "failed"}
        lifecycle = prepare_worker_ensure_lifecycle(
            initial_worker_lifecycle_state(now=timestamp)
            if existing is None
            else resources.lifecycle_from_annotations(dict(existing.metadata.annotations or {}), now=timestamp),
            now=timestamp,
            should_restart=should_restart,
            reapplying=True,
        )
        annotations = resources.metadata_annotations(
            worker_key=worker_key,
            state_subpath=state_subpath,
            state=lifecycle,
        )
        reporter: WorkerStartReporter | None = None
        destructive_failure_allowed = current_handle is None or current_handle.status != "ready"
        if should_restart or existing is None or not self._deployment_ready(existing):
            reporter = self._progress.start_reporter(spec)
        auth_secret_applied = False
        try:
            if existing is None and ephemeral_pod:
                self._admit_ephemeral_worker(spec)
                admitted_ephemeral = True
            if not self.config.scratch_only:
                if existing is None and pinned_worker_kind(worker_key) is not None:
                    self._prepare_pinned_state(worker_key, state_subpath, launch, sandbox=spec.sandbox)
                # kubelet binds read-only mirror subPaths during pod startup.
                get_runtime_credentials_manager(self.runtime_paths).for_worker(worker_key)
            # kubelet creates missing subPath sources as root, so shared workspaces exist first;
            # the cache keeps these mounts to notice a workspace that appears after planning.
            workspace_mounts = self._plan_workspace_mounts(spec, launch, create_shared=True)
            shared_directory_mounts = self._plan_shared_directory_mounts(spec, launch)
            self._resources.apply_auth_secret(worker_key=worker_key, worker_id=worker_id)
            auth_secret_applied = True
            replacing_stale_worker = False
            while True:
                recreated, ssh = self._resources.apply_deployment(
                    worker_key=worker_key,
                    worker_id=worker_id,
                    state_subpath=state_subpath,
                    annotations=annotations,
                    replicas=1,
                    launch=launch,
                    private_agent_names=spec.private_agent_names,
                    state_scope_worker_key=spec.state_scope_worker_key,
                    resource_profile=spec.resource_profile,
                    sandbox=spec.sandbox,
                    sandbox_agent_name=spec.sandbox_agent_name,
                    image=spec.environment.image if spec.environment is not None else None,
                    recreate=replacing_stale_worker,
                    resource_scope_worker_key=resource_scope_worker_key,
                )
                startup_triggered = should_restart or recreated
                destructive_failure_allowed = destructive_failure_allowed or startup_triggered
                if startup_triggered and reporter is None:
                    reporter = self._progress.start_reporter(spec)
                if recreated and (replacing_stale_worker or not should_restart):
                    lifecycle = prepare_worker_ensure_lifecycle(lifecycle, now=timestamp, should_restart=True)
                    annotations = resources.metadata_annotations(
                        worker_key=worker_key,
                        state_subpath=state_subpath,
                        state=lifecycle,
                    )
                    self._resources.patch_deployment(worker_id, annotations=annotations)
                self._sync_shared_credentials(spec, launch)
                # The Service follows the mark of the template just rendered, never a second reading of the plan.
                self._resources.apply_service(worker_id, ssh=ssh)
                deployment = self._resources.wait_for_ready(
                    worker_id,
                    timeout_seconds=self.config.ready_timeout_seconds,
                    deployment_ready_fn=self._deployment_ready,
                    on_poll_tick=None if reporter is None else reporter.on_poll_tick,
                )
                if reporter is not None:
                    reporter.mark("pod_ready")
                health = self._compatible_worker_health(
                    worker_id,
                    environment=spec.environment,
                    is_replacement=replacing_stale_worker,
                )
                if health is not None:
                    if reporter is not None:
                        reporter.mark("healthy")
                    break
                # Replacing the pod lets kubelet resolve a mutable tag again under `Always`, even without drift.
                replacing_stale_worker = True
            destructive_failure_allowed = False
            lifecycle = mark_worker_ready(lifecycle, now=timestamp)
            final_annotations = resources.metadata_annotations(
                worker_key=worker_key,
                state_subpath=state_subpath,
                state=lifecycle,
            )
            self._resources.patch_deployment(worker_id, annotations=final_annotations)
        except Exception as exc:
            failure_reason = str(exc)
            if reporter is not None:
                reporter.finish(exc)
            self._record_startup_failure_or_cleanup_secret(
                worker_key=worker_key,
                worker_id=worker_id,
                failure_reason=failure_reason,
                timestamp=timestamp,
                annotations=annotations,
                destructive_failure_allowed=destructive_failure_allowed,
                auth_secret_applied=auth_secret_applied,
            )
            if isinstance(exc, WorkerBackendError):
                raise
            raise WorkerBackendError(failure_reason) from exc
        finally:
            if admitted_ephemeral:
                with self._ephemeral_admission_lock:
                    self._starting_ephemeral_workers.discard(worker_key)

        if reporter is not None and spec.wait_for_setup:
            self._setup_waits[worker_key] = (threading.Lock(), [(worker_id, reporter, health)])
        elif reporter is not None:  # A caller that only shows the worker needs it to answer, not to run tools.
            reporter.finish(None)
        final_deployment_annotations = {
            **dict(deployment.metadata.annotations or {}),
            **final_annotations,
        }
        handle = self._handle_from_deployment(
            deployment,
            now=timestamp,
            annotations_override=final_deployment_annotations,
        )
        self._store_ready_worker(
            _ReadyWorkerCacheEntry(
                spec=spec,
                launch_digest=launch.digest,
                worker_id=worker_id,
                incarnation=deployment.metadata.uid,
                state_subpath=state_subpath,
                ssh=handle.ssh_endpoint is not None,
                lifecycle=lifecycle,
                validated_at=timestamp,
                workspace_mounts=workspace_mounts,
                shared_directory_mounts=shared_directory_mounts,
            ),
        )
        return handle

    def _wait_for_worker_setup(self, worker_id: str, reporter: WorkerStartReporter, health: httpx.Response) -> None:
        """Wait while a worker that just started reports it is still preparing itself, reporting that as progress.

        The worker is ready already and prepares on its first call whatever is still missing, so the call goes on when
        the setup ends, fails, outlasts ``setup_timeout_seconds``, or the worker reports no setup at all.
        """
        reporter.preparing()
        deadline = time.monotonic() + self.config.setup_timeout_seconds
        try:
            while (setup := _reported_setup(health)) == "preparing":
                time.sleep(min(_SETUP_POLL_INTERVAL_SECONDS, max(deadline - time.monotonic(), 0.0)))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    health = self._resources.read_worker_health(
                        worker_id,
                        timeout_seconds=min(_SETUP_HEALTH_TIMEOUT_SECONDS, remaining),
                    )
                except WorkerBackendError:
                    break
            if setup is not None and setup != "ready":
                logger.warning("Worker %s did not finish its setup (%s); its first call prepares it", worker_id, setup)
        finally:
            reporter.finish(None)

    def _compatible_worker_health(
        self,
        worker_id: str,
        *,
        environment: WorkerEnvironment | None,
        is_replacement: bool,
    ) -> httpx.Response | None:
        """Return the ready worker's health answer, or None when it speaks another protocol and gets replaced.

        A replacement that still speaks another protocol is refused.
        """
        health = self._resources.read_worker_health(worker_id, timeout_seconds=self.config.ready_timeout_seconds)
        worker = (
            f"Kubernetes worker image '{self.config.image}'"
            if environment is None
            else f"Kubernetes worker environment '{environment.alias}'"
        )
        mismatch = ready_worker_protocol_mismatch(
            health,
            worker=worker,
            # Alternate environments pin a digest, and `Always` resolves mutable tags on each start.
            older_worker_hint=_CACHED_IMAGE_HINT
            if environment is None and self.config.image_pull_policy != "Always"
            else None,
            newer_worker_hint=_RESTART_RUNTIME_HINT if environment is None else None,
        )
        if mismatch is not None and is_replacement:
            # A worker is replaced once; a replacement that still mismatches fails the request.
            raise WorkerBackendError(mismatch.error)
        return health if mismatch is None else None

    def touch_worker(self, worker_key: str, *, now: float | None = None) -> WorkerHandle | None:
        """Refresh last-used metadata for one existing worker, never moving its last use back."""
        # Ordinary scopes and pins cannot identify a scratch worker.
        if self.config.scratch_only and (
            resolved_worker_key_scope(worker_key) != "user_agent"
            or pinned_worker_kind(worker_key) not in {"named", "subagent"}
        ):
            return None
        timestamp = time.time() if now is None else now
        handle = self._touch_worker(self._backend_key(worker_key), now=timestamp)
        return self._local_handle(handle, worker_key) if handle is not None else None

    def _touch_worker(self, worker_key: str, *, now: float) -> WorkerHandle | None:
        if (timeout := self._maintenance_request_timeout) is not None:
            return self._touch_auxiliary_worker(worker_key, now=now, timeout=timeout)
        with self._worker_locks.for_key(worker_key):
            cached_handle = self._touch_cached_worker(worker_key, now=now)
            if cached_handle is not None:
                return cached_handle

            worker_id = self._worker_id(worker_key)
            deployment = self._resources.read_deployment(worker_id)
            if deployment is None:
                return None
            if self.config.scratch_only:
                if deployment.metadata.deletion_timestamp is not None:
                    return None
                self._require_scratch_identity(deployment, worker_key)

            annotations = resources.with_lifecycle_transition(
                deployment.metadata.annotations or {},
                lambda state: touch_worker_lifecycle(state, now=max(now, state.last_used_at)),
                now=now,
            )
            if self.config.scratch_only:
                if not self._resources.patch_deployment_annotations(
                    worker_id,
                    annotations=annotations,
                    uid=deployment.metadata.uid,
                ):
                    return None
            else:
                self._resources.patch_deployment(worker_id, annotations=annotations)
            return self._handle_from_deployment(
                deployment,
                now=now,
                annotations_override=annotations,
            )

    def _touch_auxiliary_worker(self, worker_key: str, *, now: float, timeout: float) -> WorkerHandle | None:
        """Refresh scratch usage within a bounded budget, or signal maintenance to retry."""
        lock = self._worker_locks.for_key(worker_key)
        deadline = time.monotonic() + timeout

        def remaining() -> float:
            budget = deadline - time.monotonic()
            if budget <= 0:
                raise TimeoutError
            return budget

        if not lock.acquire(timeout=timeout):
            logger.warning("Auxiliary worker %s idle refresh skipped: busy", worker_log_id(worker_key))
            msg = "Auxiliary worker idle refresh lock is busy."
            raise AuxiliaryWorkerTouchError(msg)
        try:
            worker_id = self._worker_id(worker_key)
            deployment = self._resources.read_deployment(worker_id, request_timeout=remaining())
            if deployment is None or deployment.metadata.deletion_timestamp is not None:
                return None
            self._require_scratch_identity(deployment, worker_key)
            uid = deployment.metadata.uid
            entry = self._cached_ready_worker(worker_key, now=now)
            if entry is not None and entry.incarnation != uid:
                self._invalidate_ready_worker(worker_key)
                return None
            current = deployment.metadata.annotations or {}
            state = resources.lifecycle_from_annotations(current, now=now)
            lifecycle = touch_worker_lifecycle(state, now=max(now, state.last_used_at))
            annotations = resources.usage_annotations(lifecycle)
            patch = self._resources.patch_deployment_annotations
            if not patch(worker_id, annotations=annotations, request_timeout=remaining(), uid=uid):
                return None
            if entry is not None:
                self._store_ready_worker(replace(entry, lifecycle=lifecycle))
            return self._handle_from_deployment(deployment, now=now, annotations_override=current | annotations)
        except Exception as exc:
            logger.warning("Scratch worker %s touch failed (%s)", worker_log_id(worker_key), type(exc).__name__)
            msg = "Auxiliary worker idle refresh failed."
            raise AuxiliaryWorkerTouchError(msg) from None
        finally:
            lock.release()

    def get_worker(self, worker_key: str, *, now: float | None = None) -> WorkerHandle | None:
        """Read one in-scope Deployment for the requested worker key."""
        timestamp = time.time() if now is None else now
        backend_key = self._backend_key(worker_key)
        deployment = self._resources.read_deployment(self._worker_id(backend_key))
        if (
            deployment is None
            or (deployment.metadata.annotations or {}).get(resources.ANNOTATION_WORKER_KEY) != backend_key
            or not self._resources.matches_discovery_labels(deployment)
        ):
            return None
        return self._local_handle(self._handle_from_deployment(deployment, now=timestamp), worker_key)

    def list_workers(self, *, include_idle: bool = True, now: float | None = None) -> list[WorkerHandle]:
        """List workers known to this backend."""
        timestamp = time.time() if now is None else now
        handles = [
            self._handle_from_deployment(deployment, now=timestamp) for deployment in self._resources.list_deployments()
        ]
        return filter_and_sort_worker_handles(handles, include_idle)

    def has_named_worker(self, worker_key: str) -> bool:
        """Check one deployed named worker without listing the fleet."""
        worker_key = self._backend_key(worker_key)
        with _named_worker_admission_read() as timeout:
            deployment = self._resources.read_deployment(self._worker_id(worker_key), request_timeout=timeout)
        if (
            deployment is None
            or deployment.metadata.deletion_timestamp is not None
            or (deployment.metadata.annotations or {}).get(resources.ANNOTATION_WORKER_KEY) != worker_key
        ):
            self._invalidate_ready_worker(worker_key)
            return False
        with self._ready_workers_lock:
            cached = self._ready_workers.get(worker_key)
            if cached is not None and (not deployment.spec.replicas or deployment.metadata.uid != cached.incarnation):
                self._ready_workers.pop(worker_key, None)
        return True

    def _is_ephemeral_sandbox_deployment(self, deployment: resources.KubernetesDeployment) -> str | None:
        if deployment.metadata.deletion_timestamp is not None:
            return None
        annotations = dict(deployment.metadata.annotations or {})
        key = annotations.get(resources.ANNOTATION_WORKER_KEY, "")
        kind = pinned_worker_kind(key)
        if kind == "named":
            return key
        if kind == "subagent" and (
            (deployment.metadata.labels or {}).get(LABEL_WORKER_SANDBOX) == "true"
            or resources.parse_sandbox_annotation(annotations) is not None
        ):
            return key
        return None

    def _is_obsolete_scratch_worker(self, deployment: resources.KubernetesRunnerDeployment, worker_key: str) -> bool:
        """Check for a scratch worker this primary can no longer reach by identity or auth."""
        # LEGACY_COMPAT: Recognize scratch Deployments that used primary worker keys.
        # Legacy format: raw pinned keys in scratch Deployment annotations.
        # Last legacy release: the last scratch release before opaque runner keys ship; v2026.12.570 when verified.
        # Handling: retire by the original key without adopting or rewriting the worker.
        # Coverage: tests/test_kubernetes_scratch_workers.py (same-token-upgrade).
        return self.config.scratch_only and (
            _SCRATCH_KEY_PATTERN.fullmatch(worker_key) is None
            or self._resources.has_stale_runner_auth(deployment, worker_key)
        )

    def _admit_ephemeral_worker(self, spec: WorkerSpec) -> None:
        """Reserve one combined ephemeral sandbox/named-worker slot against ``named_workers_max``."""
        worker_key = spec.worker_key
        is_sandboxed = spec.sandbox is not None
        worker_label = "sandboxed worker" if is_sandboxed else "named worker"
        with self._ephemeral_admission_lock:
            if self.named_workers_max < 1:
                disabled_label = "Ephemeral sandboxed workers" if is_sandboxed else "Named workers"
                msg = f"{disabled_label} are disabled on this deployment (named_workers_max is 0)."
                raise WorkerBackendError(msg)
            with _named_worker_admission_read() as timeout:
                deployments = self._resources.list_deployments(request_timeout=timeout)
            live = set()
            for deployment in deployments:
                if (key := self._is_ephemeral_sandbox_deployment(deployment)) is None:
                    continue
                # The namespace can run out of pods before MindRoom runs out of worker slots.
                if self._is_obsolete_scratch_worker(deployment, key) and self._retire_obsolete_scratch_worker(
                    key,
                    worker_id=deployment.metadata.name,
                ):
                    continue
                live.add(key)
            counted = live | self._starting_ephemeral_workers
            if worker_key not in counted and len(counted) >= self.named_workers_max:
                msg = (
                    f"Cannot start {worker_label}: this deployment already has its limit of "
                    f"{self.named_workers_max} ephemeral named/sandbox workers. Try again later."
                )
                raise WorkerBackendError(msg)
            self._starting_ephemeral_workers.add(worker_key)

    def _retire_obsolete_scratch_worker(self, worker_key: str, *, worker_id: str) -> bool:
        """Free a slot only after confirming the obsolete worker is gone."""
        from urllib3 import exceptions  # noqa: PLC0415 - Keep the optional Kubernetes transport off the import path.

        if worker_id != self._worker_id(worker_key):
            return False
        lock = self._worker_locks.for_key(worker_key)
        if not lock.acquire(blocking=False):
            return False
        try:
            with _named_worker_admission_read() as timeout:
                deployment = self._resources.read_deployment(worker_id, request_timeout=timeout)
            if deployment is not None:
                if not self._resources.matches_discovery_labels(deployment):
                    return False
                self._require_scratch_identity(deployment, worker_key)
                if not self._is_obsolete_scratch_worker(deployment, worker_key):
                    return False
                self._delete_worker_resources(worker_key, worker_id, uid=deployment.metadata.uid)
        except (WorkerBackendError, self._resources.api_exception, exceptions.HTTPError, OSError) as exc:
            logger.warning(
                "Obsolete scratch worker %s could not be retired (%s)",
                worker_log_id(worker_key),
                type(exc).__name__,
            )
            return False
        else:
            return True
        finally:
            lock.release()

    def named_worker_keys(self) -> frozenset[str]:
        """Return the keys of running or stopped named workers that can still be reached."""
        with _named_worker_admission_read() as timeout:
            deployments = self._resources.list_deployments(request_timeout=timeout)
        keys = set()
        for deployment in deployments:
            key = (deployment.metadata.annotations or {}).get(resources.ANNOTATION_WORKER_KEY, "")
            if deployment.metadata.deletion_timestamp is not None or pinned_worker_kind(key) != "named":
                continue
            # Obsolete scratch workers still take physical slots until retired.
            if self._is_obsolete_scratch_worker(deployment, key):
                continue
            keys.add(self.named_worker_inventory_key(key))
        return frozenset(keys)

    def named_worker_inventory_key(self, worker_key: str) -> str:
        """Use the same opaque key for named-worker quota accounting and external discovery."""
        return self._backend_key(worker_key)

    def cleanup_idle_workers(self, *, now: float | None = None) -> list[WorkerHandle]:
        """Scale idle workers to zero while retaining their state, and remove expired subagent workers with theirs."""
        timestamp = time.time() if now is None else now
        return self._cleanup_idle_deployments(self._resources.list_deployments(), now=timestamp)

    def retire_worker(self, worker_key: str) -> None:
        """Remove one exact Kubernetes worker and all backend-owned state."""
        worker_key = self._backend_key(worker_key)
        with self._worker_locks.for_key(worker_key):
            self._retire_worker_locked(worker_key)

    def _require_scratch_identity(self, deployment: resources.KubernetesDeployment, worker_key: str) -> None:
        if (
            (deployment.metadata.labels or {}).get(SCRATCH_WORKER_LABEL) != "true"
            or (deployment.metadata.annotations or {}).get(resources.ANNOTATION_WORKER_KEY) != worker_key
            or not deployment.metadata.uid
        ):
            msg = "Kubernetes Deployment does not match the off-cluster scratch worker identity."
            raise WorkerBackendError(msg)

    def _retire_worker_locked(self, worker_key: str) -> None:
        worker_id = self._worker_id(worker_key)
        state_subpath = self._state_subpath(worker_key)
        state_parts = tuple(part for part in state_subpath.split("/") if part)
        if not state_parts:
            msg = f"Kubernetes worker state path is invalid for retirement: {state_subpath!r}."
            raise WorkerBackendError(msg)
        try:
            if self.config.scratch_only:
                deployment = self._resources.read_deployment(worker_id)
                if deployment is not None:
                    self._require_scratch_identity(deployment, worker_key)
                    self._delete_worker_resources(worker_key, worker_id, uid=deployment.metadata.uid)
                return
            self._require_retirement_deployment(worker_id, worker_key, state_subpath)
            with (
                open_worker_state_root(
                    self.storage_root,
                    workers_subpath=state_parts[:-1],
                    worker_name=state_parts[-1],
                ) as state,
                state.retire(worker_key, _STATE_IDENTITY_PATH, _STATE_IDENTITY_FIELD_PATH),
            ):
                self._delete_worker_resources(worker_key, worker_id)
        except WorkerBackendError:
            raise
        except (OSError, RecursionError, TypeError, ValueError, self._resources.api_exception) as exc:
            msg = f"Failed to retire Kubernetes worker '{worker_log_id(worker_key)}': {exc}"
            raise WorkerBackendError(msg) from exc

    def _delete_worker_resources(self, worker_key: str, worker_id: str, *, uid: str | None = None) -> None:
        self._invalidate_ready_worker(worker_key)
        self._resources.delete_service(worker_id)
        self._resources.delete_secret(worker_id)
        # Delete the Deployment last so idle cleanup can retry any incomplete retirement.
        self._resources.delete_deployment(worker_id, timeout_seconds=self.config.ready_timeout_seconds, uid=uid)

    def _prepare_pinned_state(
        self,
        worker_key: str,
        state_subpath: str,
        launch: WorkerLaunchConfig,
        *,
        sandbox: WorkerSandboxConfig | None = None,
    ) -> None:
        """Finish an interrupted retirement, then record ownership before provisioning credentials."""
        prefix, _, name = state_subpath.rpartition("/")
        with open_worker_state_root(
            self.storage_root,
            workers_subpath=tuple(prefix.split("/")) if prefix else (),
            worker_name=name,
        ) as state:
            if state.worker_fd is not None:
                # A legacy failed start can leave state without a manifest. A conflicting key is never reusable.
                require_worker_identity(
                    state.worker_fd,
                    worker_key,
                    identity_path=_STATE_IDENTITY_PATH,
                    identity_field_path=_STATE_IDENTITY_FIELD_PATH,
                    allow_missing=True,
                )
            retiring = state.retirement_key() == worker_key
        if retiring:
            self._retire_worker_locked(worker_key)
        self.storage_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with open_directory_within_root(self.storage_root, state_subpath, create=True, mode=0o700):
            self._resources.write_startup_manifest(
                worker_key=worker_key,
                state_subpath=state_subpath,
                launch=launch,
                sandbox=sandbox,
            )

    def _require_retirement_deployment(self, worker_id: str, worker_key: str, state_subpath: str) -> None:
        """Refuse a retirement whose Deployment belongs to another worker or state."""
        deployment = self._resources.read_deployment(worker_id)
        if deployment is None:
            return
        annotations = dict(deployment.metadata.annotations or {})
        if annotations.get(resources.ANNOTATION_WORKER_KEY) != worker_key:
            msg = f"Kubernetes worker Deployment does not match retirement key '{worker_log_id(worker_key)}'."
            raise WorkerBackendError(msg)
        if annotations.get(resources.ANNOTATION_STATE_SUBPATH) != state_subpath:
            msg = f"Kubernetes worker Deployment does not match retirement state for '{worker_log_id(worker_key)}'."
            raise WorkerBackendError(msg)

    def _cleanup_idle_deployments(
        self,
        deployments: Sequence[resources.KubernetesRunnerDeployment],
        *,
        now: float,
    ) -> list[WorkerHandle]:
        """Nominate idle workers from a snapshot, then recheck under their startup lock."""
        cleaned: list[WorkerHandle] = []
        for deployment in deployments:
            handle = self._handle_from_deployment(deployment, now=now)
            if self._is_obsolete_scratch_worker(deployment, handle.worker_key):
                if self._retire_obsolete_scratch_worker(handle.worker_key, worker_id=handle.worker_id):
                    cleaned.append(handle)
                continue
            if self._cleanup_action(handle, deployment, now=now) is None:
                continue
            worker_lock = self._worker_locks.for_key(handle.worker_key)
            if not worker_lock.acquire(blocking=False):
                continue
            try:
                live = self._resources.read_deployment(handle.worker_id)
                if live is None:
                    continue
                handle = self._handle_from_deployment(live, now=now)
                action = self._cleanup_action(handle, live, now=now)
                if action is None:
                    continue
                if action == "retire":
                    if retire_pinned_worker(self._retire_worker_locked, handle.worker_key):
                        cleaned.append(handle)
                    continue
                annotations = resources.with_lifecycle_transition(
                    live.metadata.annotations or {},
                    mark_worker_idle,
                    now=now,
                )
                self._stop_worker_resources(handle.worker_id, annotations=annotations)
                self._invalidate_ready_worker(handle.worker_key)
                cleaned.append(
                    self._handle_from_deployment(
                        live,
                        now=now,
                        annotations_override=annotations,
                        replicas_override=0,
                    ),
                )
            finally:
                worker_lock.release()
        return cleaned

    def _cleanup_action(
        self,
        handle: WorkerHandle,
        deployment: resources.KubernetesDeployment,
        *,
        now: float,
    ) -> Literal["stop", "retire"] | None:
        """Return what idle cleanup does to one worker: scale it to zero, remove it, or leave it.

        A pinned worker is stopped like any idle worker once it expires, and removed on a later pass, when it runs no
        pod: the removal then returns at once, and a failed one leaves the Deployment for the next pass. A thread's own
        worker uses the general timeout; a non-sandboxed subagent's is capped at 30 minutes. Named and sandboxed
        subagent workers use their own idle timeout and a maximum age. A stopped named worker is always removed,
        because its next start replaces it anyway. A named worker an earlier process created is removed at once,
        pod and all: no reply can reach it, and until it is gone it counts against the limits of those that start.
        """
        if handle.worker_key in self._setup_waits:
            # A tool caller that waits for this worker's setup is using it now, which leaves its age as it is.
            handle = replace(handle, last_used_at=now, status="ready" if handle.status == "idle" else handle.status)
        named = pinned_worker_kind(handle.worker_key) == "named"
        sandboxed_subagent = (
            pinned_worker_kind(handle.worker_key) == "subagent"
            and resources.parse_sandbox_annotation(dict(deployment.metadata.annotations or {})) is not None
        )
        if named and handle.created_at < self._process_started_at:
            return "retire"
        expired = (
            now - handle.last_used_at >= self.config.named_worker_idle_timeout_seconds
            or now - handle.created_at >= self.config.named_worker_max_age_seconds
            if named or sandboxed_subagent
            else idle_pinned_worker_expired(handle, self.idle_timeout_seconds, now=now)
        )
        if int(deployment.spec.replicas or 0) == 0:
            return "retire" if expired or named else None
        return "stop" if handle.status == "idle" or expired else None

    def _retire_orphaned_pinned_workers(
        self,
        deployments: Sequence[resources.KubernetesDeployment],
        *,
        now: float,
    ) -> None:
        """Remove the files a worker left behind when its removal failed after its Deployment was deleted.

        Idle cleanup finds workers by their Deployments, so nothing else would retry that removal. A worker directory
        without a Deployment is eligible after the grace period if retirement began or its startup manifest names
        a pinned worker's key. Keep it while any dependent might still use it.
        """
        prefix_parts = tuple(part for part in self.config.storage_subpath_prefix.strip().split("/") if part)
        directories = worker_state_directories(self.storage_root, prefix_parts)
        deployed = {
            (deployment.metadata.annotations or {}).get(resources.ANNOTATION_STATE_SUBPATH, "").rpartition("/")[2]
            for deployment in deployments
        }
        stateless = directories - deployed
        previous = self._stateless_since
        # A concurrent sweep may publish another snapshot; this pass only visits and updates its own names.
        since = {name: previous.get(name, now) for name in stateless}
        self._stateless_since = since
        for name in sorted(stateless):
            if now - since[name] < _ORPHANED_STATE_GRACE_SECONDS:
                continue
            try:
                worker_key = self._left_behind_worker_key(prefix_parts, name)
            except OSError:
                # Unreadable now, as on a storage error, so it is read again after another grace period.
                since[name] = now
                continue
            if worker_key is None:
                since[name] = math.inf
                continue
            worker_lock = self._worker_locks.for_key(worker_key)
            if not worker_lock.acquire(blocking=False):
                continue
            try:
                if not self._resources.worker_is_orphaned(self._worker_id(worker_key)):
                    continue
                if not retire_pinned_worker(self._retire_worker_locked, worker_key):
                    # A removal that keeps failing is tried again only after another grace period.
                    since[name] = now
            finally:
                worker_lock.release()

    def _left_behind_worker_key(self, prefix_parts: tuple[str, ...], name: str) -> str | None:
        """Return the key of the worker whose removal left the directory ``name``, or None for any other directory.

        That is the key a removal that began wrote beside the directory, or else the pinned key its startup manifest
        names. A file that cannot be read raises ``OSError``.
        """
        try:
            with open_worker_state_root(self.storage_root, workers_subpath=prefix_parts, worker_name=name) as state:
                if state.worker_fd is None:
                    return None
                worker_key = state.retirement_key()
                if worker_key is None:
                    worker_key = read_worker_identity(
                        state.worker_fd,
                        identity_path=_STATE_IDENTITY_PATH,
                        identity_field_path=_STATE_IDENTITY_FIELD_PATH,
                    )
            if not isinstance(worker_key, str) or pinned_worker_kind(worker_key) is None:
                return None
        except (TypeError, ValueError):
            return None
        return worker_key if self._state_subpath(worker_key).rpartition("/")[2] == name else None

    def _reconcile_drifted_deployments(
        self,
        deployments: Sequence[resources.KubernetesDeployment],
        *,
        launch: WorkerLaunchConfig,
        now: float,
        scaled_down_worker_ids: frozenset[str],
    ) -> list[WorkerHandle]:
        """Reconcile drifted workers from one already-loaded Deployment snapshot against one launch."""
        reconciled: list[WorkerHandle] = []
        for deployment in deployments:
            handle = self._handle_from_deployment(deployment, now=now)
            if not self._is_reconcile_candidate(
                deployment,
                handle=handle,
                launch=launch,
                scaled_down=handle.worker_id in scaled_down_worker_ids,
            ):
                continue
            worker_lock = self._worker_locks.for_key(handle.worker_key)
            if not worker_lock.acquire(blocking=False):
                continue
            try:
                refreshed = self._reconcile_worker_deployment(handle, now=now)
            finally:
                worker_lock.release()
            if refreshed is not None:
                reconciled.append(refreshed)
        return reconciled

    def maintain_workers(self, *, now: float | None = None) -> WorkerMaintenanceResult:
        """Clean and reconcile workers, and remove what failed removals left behind, using one Deployment list.

        Reconciliation renders from the applied launch, so it waits until a config has been applied.
        """
        timestamp = time.time() if now is None else now
        deployments = self._resources.list_deployments(request_timeout=self._maintenance_request_timeout)
        cleaned = self._cleanup_idle_deployments(deployments, now=timestamp)
        if self.config.scratch_only:
            return WorkerMaintenanceResult(cleaned=tuple(cleaned), reconciled=())
        self._retire_orphaned_pinned_workers(deployments, now=timestamp)
        launch = self._applied_launch_or_none() if self.config.reconcile_pod_templates else None
        reconciled = (
            self._reconcile_drifted_deployments(
                deployments,
                launch=launch,
                now=timestamp,
                scaled_down_worker_ids=frozenset(worker.worker_id for worker in cleaned),
            )
            if launch is not None
            else []
        )
        return WorkerMaintenanceResult(cleaned=tuple(cleaned), reconciled=tuple(reconciled))

    def _applied_launch_or_none(self) -> WorkerLaunchConfig | None:
        try:
            return self._current_launch()
        except WorkerBackendError:
            return None

    def _is_reconcile_candidate(
        self,
        deployment: resources.KubernetesDeployment,
        *,
        handle: WorkerHandle,
        launch: WorkerLaunchConfig,
        scaled_down: bool,
    ) -> bool:
        """Return whether one Deployment is a scaled-down worker with a drifted pod template.

        ``scaled_down`` marks workers this same maintenance pass just scaled to
        zero, whose snapshot still reports the pre-cleanup replica count.
        """
        if handle.status != "idle" or (not scaled_down and int(deployment.spec.replicas or 0) != 0):
            return False
        annotations = dict(deployment.metadata.annotations or {})
        private_agent_names = resources.parse_private_agent_names_annotation(annotations)
        state_scope_worker_key = resources.parse_state_scope_worker_key_annotation(annotations)
        resource_profile = resources.parse_resource_profile_annotation(annotations)
        if private_agent_names is None and resolved_worker_key_scope(handle.worker_key) == "user_agent":
            # Deployments created before visibility persistence cannot be rebuilt
            # deterministically; the ensure-time hash check recreates them on next use.
            logger.debug(
                "Deferring pod-template reconciliation for worker %s: no persisted private-agent visibility",
                worker_log_id(handle.worker_key),
            )
            return False
        try:
            sandbox = resources.parse_sandbox_annotation(annotations)
            return self._resources.deployment_template_drifted(
                deployment,
                worker_key=handle.worker_key,
                worker_id=handle.worker_id,
                state_subpath=self._state_subpath(handle.worker_key),
                launch=launch,
                private_agent_names=private_agent_names,
                state_scope_worker_key=state_scope_worker_key,
                resource_profile=resource_profile,
                sandbox=sandbox,
                sandbox_agent_name=annotations.get(resources.ANNOTATION_SANDBOX_AGENT_NAME),
                image=_reconcile_worker_image(annotations, sandbox),
            )
        except WorkerBackendError:
            logger.warning(
                "Skipping pod-template reconciliation for worker %s",
                worker_log_id(handle.worker_key),
                exc_info=True,
            )
            return False

    def _reconcile_worker_deployment(self, handle: WorkerHandle, *, now: float) -> WorkerHandle | None:
        """Recreate one nominated worker after re-validating a fresh read and the applied launch under its lock.

        The list snapshot can be stale: a worker provisioned between the snapshot
        and the lock acquisition must not be scaled back down, nor rendered from a launch older than its own.
        """
        launch = self._applied_launch_or_none()
        if launch is None:
            return None
        live = self._resources.read_deployment(handle.worker_id)
        if live is None:
            return None
        live_handle = self._handle_from_deployment(live, now=now)
        if not self._is_reconcile_candidate(live, handle=live_handle, launch=launch, scaled_down=False):
            return None
        annotations = dict(live.metadata.annotations or {})
        try:
            sandbox = resources.parse_sandbox_annotation(annotations)
            self._resources.apply_deployment(
                worker_key=live_handle.worker_key,
                worker_id=live_handle.worker_id,
                state_subpath=self._state_subpath(live_handle.worker_key),
                annotations=annotations,
                replicas=0,
                launch=launch,
                private_agent_names=resources.parse_private_agent_names_annotation(annotations),
                state_scope_worker_key=resources.parse_state_scope_worker_key_annotation(annotations),
                resource_profile=resources.parse_resource_profile_annotation(annotations),
                sandbox=sandbox,
                sandbox_agent_name=annotations.get(resources.ANNOTATION_SANDBOX_AGENT_NAME),
                image=_reconcile_worker_image(annotations, sandbox),
            )
        except WorkerBackendError:
            logger.warning(
                "Skipping pod-template reconciliation for worker %s",
                worker_log_id(live_handle.worker_key),
                exc_info=True,
            )
            return None
        # The recreate keeps the lifecycle annotations and zero replicas, so the
        # handle projected from the live read still describes the reconciled worker.
        return live_handle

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
        """Record a failed worker startup or execution, optionally leaving the worker running."""
        timestamp = time.time() if now is None else now
        backend_key = self._backend_key(worker_key)
        with self._worker_locks.for_key(backend_key):
            handle = self._record_failure_locked(
                backend_key,
                failure_reason,
                now=timestamp,
                startup_count=startup_count,
                incarnation=incarnation,
                stop=stop,
            )
            return self._local_handle(handle, worker_key)

    def _record_failure_locked(
        self,
        worker_key: str,
        failure_reason: str,
        *,
        now: float,
        annotations_override: dict[str, str] | None = None,
        startup_count: int | None = None,
        incarnation: str | None = None,
        stop: bool = True,
    ) -> WorkerHandle:
        """Invalidate cached readiness and stop the worker when required, under the provisioning lock."""
        worker_id = self._worker_id(worker_key)
        deployment = self._resources.read_deployment(worker_id)
        if deployment is None:
            msg = f"Unknown worker '{worker_log_id(worker_key)}' for Kubernetes failure recording."
            raise WorkerBackendError(msg)
        if self.config.scratch_only:
            self._require_scratch_identity(deployment, worker_key)
            # Exceptions and runner responses can quote the command or its output; keep only status in Kubernetes.
            failure_reason = "Scratch worker failed; see the primary for details."
        current = self._handle_from_deployment(deployment, now=now)
        if (startup_count is not None and current.startup_count != startup_count) or (
            incarnation is not None and current.incarnation != incarnation
        ):
            # The request failed on a pod this worker has since replaced, such as for a new workspace mount, or on a
            # named worker whose Deployment a new one replaced, which counts its starts from one again.
            return current
        self._invalidate_ready_worker(worker_key)
        # Named-worker replies announce an empty start only after Deployment replacement, not pod replacement.
        if not stop and pinned_worker_kind(worker_key) != "named":
            return current

        annotations = resources.with_lifecycle_transition(
            {**(deployment.metadata.annotations or {}), **(annotations_override or {})},
            lambda state: mark_worker_failed(state, now=now, failure_reason=failure_reason),
            now=now,
        )
        self._stop_worker_resources(worker_id, annotations=annotations)
        return self._handle_from_deployment(
            deployment,
            now=now,
            annotations_override=annotations,
            replicas_override=0,
        )

    def _sync_shared_credentials(self, spec: WorkerSpec, launch: WorkerLaunchConfig) -> None:
        if self.config.scratch_only:
            return
        sync_shared_credentials_to_worker(
            spec.worker_key,
            allowed_services=mirrored_credential_services(spec, launch),
            credentials_manager=get_runtime_credentials_manager(self.runtime_paths),
        )

    def _plan_workspace_mounts(
        self,
        spec: WorkerSpec,
        launch: WorkerLaunchConfig,
        *,
        create_shared: bool,
        prepare_private: bool = False,
    ) -> tuple[ScopedWorkspaceMount, ...]:
        return self._resources.plan_workspace_mounts(
            spec.worker_key,
            private_agent_names=spec.private_agent_names,
            agent_policies=launch.agent_policies,
            state_scope_worker_key=spec.state_scope_worker_key,
            sandbox=spec.sandbox,
            sandbox_agent_name=spec.sandbox_agent_name,
            create_shared=create_shared,
            prepare_private=prepare_private,
        )

    def _plan_shared_directory_mounts(
        self,
        spec: WorkerSpec,
        launch: WorkerLaunchConfig,
    ) -> tuple[SharedDirectoryMount, ...]:
        if spec.sandbox is not None:
            return ()
        return self._resources.plan_shared_directory_mounts(
            spec.worker_key,
            state_scope_worker_key=spec.state_scope_worker_key,
            agent_policies=launch.agent_policies,
        )

    def _reuse_cached_ready_worker(
        self,
        spec: WorkerSpec,
        launch: WorkerLaunchConfig,
        *,
        now: float,
    ) -> WorkerHandle | None:
        entry = self._cached_ready_worker(spec.worker_key, spec=spec, launch=launch, now=now)
        if entry is None:
            return None
        # User workers and unmounted workers can gain a workspace while running, and mounted sandbox workers
        # must re-verify mount_dir existence and inode on cache hits.
        state_scope_worker_key = resolve_state_scope_worker_key(spec.worker_key, spec.state_scope_worker_key)
        prepare_private = resolved_worker_key_scope(state_scope_worker_key) == "user"
        recheck_workspace_mounts = (
            not entry.workspace_mounts
            or prepare_private
            or (spec.sandbox is not None and spec.sandbox.mount_dir is not None)
        )
        if recheck_workspace_mounts and entry.workspace_mounts != self._plan_workspace_mounts(
            spec,
            launch,
            create_shared=False,
            prepare_private=prepare_private,
        ):
            self._invalidate_ready_worker(spec.worker_key)
            return None
        # Shared directories change at runtime, so the Deployment is re-applied whenever their mounts differ.
        # So it is when the tailnet SSH mark differs, which follows config the launch digest leaves out.
        shared_directory_mounts = self._plan_shared_directory_mounts(spec, launch)
        if entry.shared_directory_mounts != shared_directory_mounts or entry.ssh != self._resources.tailnet_ssh_marked(
            spec.worker_key,
            launch,
            spec.state_scope_worker_key,
        ):
            self._invalidate_ready_worker(spec.worker_key)
            return None
        try:
            handle = self._patch_cached_worker_usage(entry, now=now)
            if handle is None:
                return None
            self._sync_shared_credentials(spec, launch)
        except WorkerBackendError:
            self._invalidate_ready_worker(spec.worker_key)
            raise
        except Exception as exc:
            self._invalidate_ready_worker(spec.worker_key)
            raise WorkerBackendError(str(exc)) from exc
        return handle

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
        spec: WorkerSpec | None = None,
        launch: WorkerLaunchConfig | None = None,
        now: float,
    ) -> _ReadyWorkerCacheEntry | None:
        with self._ready_workers_lock:
            entry = self._ready_workers.get(worker_key)
            if entry is None:
                return None
            cache_invalid = (
                (spec is not None and entry.spec != spec)
                or (launch is not None and entry.launch_digest != launch.digest)
                or now - entry.validated_at >= _READY_WORKER_REVALIDATE_SECONDS
                or now - entry.lifecycle.last_used_at >= self.idle_timeout_seconds
            )
            if cache_invalid:
                self._ready_workers.pop(worker_key, None)
                return None
            return entry

    def _touch_cached_worker(self, worker_key: str, *, now: float) -> WorkerHandle | None:
        entry = self._cached_ready_worker(worker_key, now=now)
        if entry is None:
            return None
        return self._patch_cached_worker_usage(entry, now=now)

    def _patch_cached_worker_usage(self, entry: _ReadyWorkerCacheEntry, *, now: float) -> WorkerHandle | None:
        if self.config.scratch_only:
            live = self._resources.read_deployment(entry.worker_id)
            if live is None or live.metadata.uid != entry.incarnation or live.metadata.deletion_timestamp is not None:
                self._invalidate_ready_worker(entry.spec.worker_key)
                return None
            self._require_scratch_identity(live, entry.spec.worker_key)
        # A cached worker was ready when cached, so its touch writes it as ready without reading its Deployment.
        lifecycle = mark_worker_ready(entry.lifecycle, now=max(now, entry.lifecycle.last_used_at))
        exists = self._resources.patch_deployment_annotations(
            entry.worker_id,
            annotations=resources.usage_annotations(lifecycle),
            uid=entry.incarnation if self.config.scratch_only else None,
        )
        if not exists:
            self._invalidate_ready_worker(entry.spec.worker_key)
            return None
        self._store_ready_worker(replace(entry, lifecycle=lifecycle))
        return self._handle(
            entry.worker_id,
            entry.spec.worker_key,
            lifecycle,
            "ready",
            state_subpath=entry.state_subpath,
            ssh=entry.ssh,
            incarnation=entry.incarnation,
        )

    def _record_startup_failure_or_cleanup_secret(
        self,
        *,
        worker_key: str,
        worker_id: str,
        failure_reason: str,
        timestamp: float,
        annotations: dict[str, str],
        destructive_failure_allowed: bool,
        auth_secret_applied: bool,
    ) -> None:
        deployment_after_failure = self._resources.read_deployment(worker_id)
        if deployment_after_failure is not None:
            if destructive_failure_allowed:
                self._record_failure_locked(
                    worker_key,
                    failure_reason,
                    now=timestamp,
                    annotations_override=annotations,
                )
        elif auth_secret_applied:
            self._resources.delete_secret(worker_id)

    def _stop_worker_resources(self, worker_id: str, *, annotations: dict[str, str]) -> None:
        """Scale one worker to zero with ``annotations``, then delete its Service and auth Secret."""
        self._resources.patch_deployment(worker_id, replicas=0, annotations=annotations)
        self._resources.delete_service(worker_id)
        self._resources.delete_secret(worker_id)

    def _backend_key(self, worker_key: str) -> str:
        return _scratch_worker_key(self.auth_token, worker_key) if self.config.scratch_only else worker_key

    def _local_handle(self, handle: WorkerHandle, worker_key: str) -> WorkerHandle:
        if not self.config.scratch_only:
            return handle
        return replace(handle, worker_key=worker_key, runner_worker_key=handle.worker_key)

    def _worker_id(self, worker_key: str) -> str:
        key = f"scratch:{worker_key}" if self.config.scratch_only else worker_key
        return worker_id_for_key(key, prefix=self.config.name_prefix)

    def _state_subpath(self, worker_key: str) -> str:
        if self.config.scratch_only:
            return "scratch"
        prefix = self.config.storage_subpath_prefix.strip().strip("/")
        worker_dir = worker_dir_name(worker_key)
        return f"{prefix}/{worker_dir}" if prefix else worker_dir

    def _deployment_ready(self, deployment: resources.KubernetesDeployment) -> bool:
        desired = int(deployment.spec.replicas or 0)
        if desired == 0:
            return True
        status = deployment.status
        if status is None:
            # A Deployment read before its controller writes status is not ready yet.
            return False
        ready = int(status.ready_replicas or 0)
        observed_generation = status.observed_generation
        generation = deployment.metadata.generation
        generation_ready = observed_generation is None or generation is None or observed_generation >= generation
        return generation_ready and ready >= desired

    def _handle_from_deployment(
        self,
        deployment: resources.KubernetesDeployment,
        *,
        now: float,
        annotations_override: dict[str, str] | None = None,
        replicas_override: int | None = None,
    ) -> WorkerHandle:
        metadata = deployment.metadata
        annotations = dict(metadata.annotations or {}) if annotations_override is None else dict(annotations_override)
        worker_key = annotations.get(resources.ANNOTATION_WORKER_KEY)
        if not worker_key:
            msg = f"Deployment '{metadata.name}' is missing worker metadata."
            raise WorkerBackendError(msg)

        worker_id = str(metadata.name)
        lifecycle = resources.lifecycle_from_annotations(annotations, now=now)
        return self._handle(
            worker_id,
            worker_key,
            lifecycle,
            self._effective_status(deployment, lifecycle, now=now, replicas_override=replicas_override),
            state_subpath=annotations.get(resources.ANNOTATION_STATE_SUBPATH, ""),
            ssh=(metadata.labels or {}).get(LABEL_TAILNET_SSH) == "true",
            incarnation=metadata.uid,
        )

    def _handle(
        self,
        worker_id: str,
        worker_key: str,
        lifecycle: WorkerLifecycleState,
        status: WorkerStatus,
        *,
        state_subpath: str,
        ssh: bool = False,
        incarnation: str | None,
    ) -> WorkerHandle:
        """Build a worker's handle; ``ssh`` says its Deployment carries the tailnet SSH mark."""
        endpoint_root = self._resources.worker_origin(worker_id)
        return worker_handle(
            worker_id=worker_id,
            worker_key=worker_key,
            lifecycle=lifecycle,
            endpoint=f"{endpoint_root}{SANDBOX_RUNNER_API_ROOT}/execute",
            auth_token=resources.worker_auth_token(self.auth_token, worker_key),
            status=status,
            backend_name=self.backend_name,
            debug_metadata={
                "namespace": self.config.namespace,
                "deployment_name": worker_id,
                "service_name": worker_id,
                "state_subpath": state_subpath,
                "api_root": f"{endpoint_root}{SANDBOX_RUNNER_API_ROOT}",
            },
            ssh_endpoint=WorkerSshEndpoint(
                host=resources.service_dns_name(worker_id, self.config.namespace),
                port=WORKER_SSH_PORT,
                projection_dir=(self.storage_root / state_subpath).resolve() / ".runtime" / "ssh",
            )
            if ssh
            else None,
            incarnation=incarnation,
        )

    def _effective_status(
        self,
        deployment: resources.KubernetesDeployment,
        lifecycle: WorkerLifecycleState,
        *,
        now: float,
        replicas_override: int | None,
    ) -> WorkerStatus:
        if lifecycle.status == "failed":
            return "failed"
        replicas = int(deployment.spec.replicas or 0) if replicas_override is None else replicas_override
        if replicas == 0:
            return "idle"
        idle_status = effective_idle_status("ready", lifecycle.last_used_at, self.idle_timeout_seconds, now)
        if lifecycle.status == "ready" and idle_status == "idle":
            return "idle"
        if not self._deployment_ready(deployment):
            return "starting"
        return idle_status
