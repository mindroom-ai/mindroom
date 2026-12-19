"""Retire unsafe worker mounts and baseline legacy workspace sources at primary startup."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING

from mindroom.config.worker_backend import WorkerBackendError, WorkerBackendKind, worker_backend_kind
from mindroom.logging_config import get_logger
from mindroom.workers.backends import docker
from mindroom.workers.backends._lifecycle import mark_worker_idle
from mindroom.workers.backends.docker_config import LABEL_STORAGE_LAYOUT, LABEL_STORAGE_LAYOUT_VALUE
from mindroom.workers.backends.kubernetes_resources import (
    ANNOTATION_TEMPLATE_HASH,
    ANNOTATION_WORKSPACE_TEMPLATE_HASH,
    LABEL_WORKER_ID,
    standalone_resource_manager,
    with_lifecycle_transition,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mindroom.constants import RuntimePaths
    from mindroom.workers.backends.kubernetes_resources import KubernetesResourceManager

__all__ = ["retire_kubernetes_state_root_worker_mounts", "retire_state_root_worker_mounts"]

logger = get_logger(__name__)

# Bounds each Kubernetes call, so an unreachable API server fails startup instead of stalling it.
_REQUEST_TIMEOUT_SECONDS = 30.0
# Covers the default 30s termination grace period of a stopped worker pod.
_POD_EXIT_TIMEOUT_SECONDS = 60.0
_POD_POLL_INTERVAL_SECONDS = 1.0


def retire_state_root_worker_mounts(runtime_paths: RuntimePaths) -> None:
    """Reconcile legacy worker mounts before primary traffic or any workspace preparation."""
    kind = worker_backend_kind(runtime_paths)
    if kind is WorkerBackendKind.DOCKER:
        _remove_docker_workers_mounting_state_roots(runtime_paths)
    elif kind is WorkerBackendKind.KUBERNETES:
        retire_kubernetes_state_root_worker_mounts(standalone_resource_manager(runtime_paths))


def _warn_to_check_for_links(backend: WorkerBackendKind, workers: list[str]) -> None:
    if workers:
        logger.warning(
            "Stopped sandbox workers that mounted whole agent state roots; "
            "check agent state roots for links they may have planted, as the migration guide describes",
            backend=backend.value,
            workers=workers,
        )


# LEGACY_COMPAT: Docker worker containers that mount whole agent state roots.
# Legacy format: containers in this runtime namespace without the mindroom.ai/storage-layout label, created by
#   releases that bind-mounted agents/<agent> and private_instances/<scope> writable.
# Last legacy release: v2026.9.326; replacement: v2026.9.327 mounts only workspaces and labels its containers.
# Handling: before the primary serves anything, remove every such container, running or stopped, so the next ensure
#   recreates it with workspace mounts; durable worker state stays. A container that cannot be removed fails startup
#   after the others were attempted, so the primary restarts until none remain.
# Coverage: tests/test_docker_worker_backend.py::test_docker_startup_removes_workers_mounting_state_roots;
#   tests/test_docker_worker_backend.py::test_docker_retirement_keeps_removing_old_containers_after_one_fails;
#   tests/test_docker_worker_backend.py::test_docker_startup_retirement_installs_the_docker_extra_like_first_use;
#   tests/test_legacy_state_root_mounts.py::test_failed_retirement_fails_startup_before_anything_serves.
def _remove_docker_workers_mounting_state_roots(runtime_paths: RuntimePaths) -> None:
    """Remove this runtime's containers created before workers mounted only workspaces."""
    removed: list[str] = []
    failed: list[str] = []
    for container in docker.list_docker_worker_containers(runtime_paths):
        if docker.container_config_labels(container).get(LABEL_STORAGE_LAYOUT) == LABEL_STORAGE_LAYOUT_VALUE:
            continue
        try:
            container.remove(force=True)
        except Exception as exc:
            failed.append(f"{container.id} ({exc})")
            continue
        removed.append(container.id)
    _warn_to_check_for_links(WorkerBackendKind.DOCKER, removed)
    if failed:
        msg = f"Failed to remove Docker workers that mount whole state roots: {', '.join(failed)}"
        raise WorkerBackendError(msg)


def _written_by_older_release(annotations: Mapping[str, str]) -> bool:
    template_hash = annotations.get(ANNOTATION_TEMPLATE_HASH)
    return template_hash is None or annotations.get(ANNOTATION_WORKSPACE_TEMPLATE_HASH) != template_hash


# LEGACY_COMPAT: Kubernetes worker Deployments whose pods mount whole agent state roots.
# Legacy format: worker Deployments whose mindroom.ai/template-hash is not the mindroom.ai/workspace-template-hash
#   this release records beside it, because an older release, including after a downgrade, wrote a template that
#   mounted agents/<agent> and private_instances/<scope> writable.
# Last legacy release: v2026.9.326; replacement: v2026.9.327 mounts only workspaces and records its template hash.
# Handling: retire before a Kubernetes primary serves, or when building the auxiliary manager before leasing it.
#   Attempt to scale all such running Deployments to zero and wait up to 60 seconds for their pods to exit,
#   ignoring evicted and completed pods.
#   A failure blocks Kubernetes primary startup or the auxiliary manager build, never Docker primary startup.
#   Scaled-down Deployments stay; ensure recreates any Deployment whose template this release did not write.
# Coverage: tests/test_kubernetes_worker_backend.py::test_kubernetes_startup_stops_workers_whose_template_mounts_state_roots;
#   tests/test_kubernetes_worker_backend.py::test_auxiliary_manager_retires_legacy_mounts_and_bounds_inventory;
#   tests/test_kubernetes_worker_backend.py::test_kubernetes_pod_wait_ignores_finished_pods;
#   tests/test_legacy_state_root_mounts.py::test_unreachable_kubernetes_api_fails_retirement;
#   tests/test_legacy_state_root_mounts.py::test_failed_retirement_fails_startup_before_anything_serves.
def retire_kubernetes_state_root_worker_mounts(resources: KubernetesResourceManager) -> None:
    """Stop unsafe workers, then baseline surviving workspace-only Deployments outside scratch mode."""
    inventory = resources.list_legacy_mount_candidates(request_timeout=_REQUEST_TIMEOUT_SECONDS)
    legacy = {
        deployment.metadata.name: deployment
        for deployment in inventory
        if _written_by_older_release(deployment.metadata.annotations or {})
    }
    apps_api, _core_api = resources.api_clients()
    now = time.time()
    stopped: list[str] = []
    failed: list[str] = []
    for deployment in legacy.values():
        if not deployment.spec.replicas:
            continue
        annotations = with_lifecycle_transition(deployment.metadata.annotations or {}, mark_worker_idle, now=now)
        try:
            apps_api.patch_namespaced_deployment(
                deployment.metadata.name,
                resources.config.namespace,
                {"metadata": {"annotations": annotations}, "spec": {"replicas": 0}},
                _request_timeout=_REQUEST_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            failed.append(f"{deployment.metadata.name} ({exc})")
            continue
        stopped.append(deployment.metadata.name)
    _warn_to_check_for_links(WorkerBackendKind.KUBERNETES, stopped)
    if failed:
        msg = f"Could not stop workers that mount whole state roots: {', '.join(failed)}"
        raise WorkerBackendError(msg)
    _wait_for_pods_to_exit(resources, set(legacy))
    if resources.config.scratch_only:
        return

    # LEGACY_COMPAT: Running, workspace-only user Deployments without a workspace-source fingerprint.
    # Legacy format: Deployment metadata has matching template hashes but no separate source fingerprint.
    # Last legacy release: Through at least v2026.12.562; replacement unreleased.
    # Handling: Baseline applied subPaths before another worker or a Files write can recreate a missing source.
    # Coverage: tests/test_user_worker_workspace_mounts.py::test_startup_preserves_drift_when_a_shared_source_is_restored.
    for deployment in inventory:
        if deployment.metadata.name not in legacy:
            resources.baseline_legacy_workspace_sources(deployment, request_timeout=_REQUEST_TIMEOUT_SECONDS)


def _wait_for_pods_to_exit(resources: KubernetesResourceManager, worker_ids: set[str]) -> None:
    _apps_api, core_api = resources.api_clients()
    deadline = time.monotonic() + _POD_EXIT_TIMEOUT_SECONDS
    while worker_ids:
        response = core_api.list_namespaced_pod(
            resources.config.namespace,
            label_selector=LABEL_WORKER_ID,
            _preload_content=False,
            _request_timeout=_REQUEST_TIMEOUT_SECONDS,
        )
        try:
            pods = json.loads(response.data).get("items") or []
        finally:
            response.release_conn()
        # Evicted and completed pod objects wait for garbage collection but no longer run; terminating pods still do.
        worker_ids &= {
            pod.get("metadata", {}).get("labels", {}).get(LABEL_WORKER_ID)
            for pod in pods
            if pod.get("status", {}).get("phase") not in {"Succeeded", "Failed"}
        }
        if not worker_ids:
            return
        if time.monotonic() >= deadline:
            msg = (
                f"Old Kubernetes worker pods did not stop within {_POD_EXIT_TIMEOUT_SECONDS:.0f}s: {sorted(worker_ids)}"
            )
            raise WorkerBackendError(msg)
        time.sleep(_POD_POLL_INTERVAL_SECONDS)
