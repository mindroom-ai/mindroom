"""Tests for the Kubernetes worker backend."""

from __future__ import annotations

import asyncio
import base64
import errno
import hashlib
import importlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
from functools import cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, Never, Self, cast
from unittest.mock import MagicMock, patch

import httpx
import pytest
from structlog.testing import capture_logs

from mindroom.config.agent import AgentConfig
from mindroom.config.main import Config
from mindroom.config.runtime import load_config
from mindroom.config.worker_backend import WorkerBackendError, WorkerBackendKind, worker_backend_kind
from mindroom.constants import (
    DEFAULT_WORKER_GRANTABLE_CREDENTIALS,
    STARTUP_MANIFEST_SANDBOX_MOUNT,
    RuntimePaths,
    deserialize_runtime_paths,
    resolve_primary_runtime_paths,
    sandbox_startup_manifest_path,
    startup_manifest_sha256,
    write_startup_manifest,
)
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.orchestration.script_checks import script_check_launch_timeout_seconds
from mindroom.private_storage.private_instance_identity_store import ensure_private_instance_identity
from mindroom.runtime_env_policy import CREDENTIALS_ENCRYPTION_KEY_ENV
from mindroom.script_runs.models import script_worker_key_for_run
from mindroom.shared_directories.store import add_shared_directory_member, create_shared_directory
from mindroom.tool_system import sandbox_proxy as sandbox_proxy_module
from mindroom.tool_system.runtime_context import CallOutputStream, call_progress_sink_scope
from mindroom.tool_system.worker_proxy_client import (
    WorkerCallCancellation,
    WorkerProxyClientConfig,
    execute_worker_proxy_request,
    record_proxy_response_failure_for_worker,
)
from mindroom.tool_system.worker_routing import (
    ToolExecutionIdentity,
    named_worker_key,
    private_instance_scope_root_path,
    resolve_unscoped_worker_key,
    resolve_worker_key,
    resolve_worker_target,
    subagent_worker_key,
    thread_worker_key,
    worker_dir_name,
    worker_id_for_key,
    worker_log_id,
    worker_root_path,
)
from mindroom.workers import progress as progress_module
from mindroom.workers import worker_retirement as worker_retirement_module
from mindroom.workers.backend import AuxiliaryWorkerTouchError, WorkerStartTimeoutError
from mindroom.workers.backends import kubernetes as kubernetes_backend_module
from mindroom.workers.backends import kubernetes_config as kubernetes_config_module
from mindroom.workers.backends import kubernetes_resources as kubernetes_resources_module
from mindroom.workers.backends import legacy_state_root_mounts
from mindroom.workers.backends.kubernetes import _KubernetesWorkerBackend, configure_kubernetes_worker_backend
from mindroom.workers.backends.kubernetes_config import SCRATCH_WORKER_LABEL, KubernetesWorkerBackendConfig
from mindroom.workers.backends.kubernetes_resources import (
    _ANNOTATION_PRIVATE_AGENT_NAMES,
    _ANNOTATION_RUNNER_TOKEN_HASH,
    _ANNOTATION_SANDBOX,
    _ANNOTATION_STARTUP_MANIFEST_HASH,
    _ANNOTATION_STATE_SCOPE_WORKER_KEY,
    ANNOTATION_TEMPLATE_HASH,
    ANNOTATION_WORKER_IMAGE,
    ANNOTATION_WORKER_KEY,
    parse_sandbox_annotation,
    worker_auth_token,
)
from mindroom.workers.in_use import maintain_leased_workers, worker_call_in_flight
from mindroom.workers.models import (
    LABEL_WORKER_SANDBOX,
    WorkerEnvironment,
    WorkerHandle,
    WorkerLaunchConfig,
    WorkerReadyProgress,
    WorkerSandboxConfig,
    WorkerSpec,
    WorkerSshEndpoint,
)
from mindroom.workers.protocol import WORKER_PROTOCOL_VERSION
from mindroom.workers.runtime import _build_worker_launch_config, configured_primary_worker_manager_identity
from tests.test_sandbox_proxy import _execute_request, _recording_client_class

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from mindroom.workers.backends.kubernetes_config import _WorkerSeccompProfile
    from mindroom.workers.models import ScriptResourceProfileName

_TEST_AUTH_TOKEN = "test-token"  # noqa: S105
_TEST_SCOPED_WORKER_KEY_A = "v1:tenant-123:shared:code"
_TEST_SCOPED_WORKER_KEY_B = "v1:tenant-123:shared:research"
_TEST_TOOL_VALIDATION_SNAPSHOT = {
    "calculator": {
        "config_fields": [],
        "agent_override_fields": [],
        "authored_override_validator": "default",
        "runtime_loadable": True,
    },
}


class _ControlledMonotonicClock:
    def __init__(self, initial_seconds: float = 0.0) -> None:
        self._now = initial_seconds
        self._condition = threading.Condition()
        self._listeners: list[Callable[[], None]] = []

    def monotonic(self) -> float:
        with self._condition:
            return self._now

    def sleep(self, seconds: float) -> None:
        self.wait_until(self.monotonic() + seconds)

    def wait_until(self, target_seconds: float) -> None:
        with self._condition:
            while self._now < target_seconds:
                self._condition.wait(timeout=0.1)

    def advance_to(self, target_seconds: float) -> None:
        with self._condition:
            assert target_seconds >= self._now
            self._now = target_seconds
            listeners = tuple(self._listeners)
            self._condition.notify_all()
        for listener in listeners:
            listener()

    def add_listener(self, listener: Callable[[], None]) -> None:
        with self._condition:
            self._listeners.append(listener)


class _ControlledCondition:
    def __init__(self, clock: _ControlledMonotonicClock) -> None:
        self._clock = clock
        self._condition = threading.Condition()
        self._wakeups = 0
        self._clock.add_listener(self._notify_from_clock)

    def __enter__(self) -> Self:
        self._condition.__enter__()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._condition.__exit__(exc_type, exc, tb)

    def wait(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else self._clock.monotonic() + timeout
        while True:
            if self._wakeups > 0:
                self._wakeups -= 1
                return True
            if deadline is not None and self._clock.monotonic() >= deadline:
                return True
            self._condition.wait(timeout=0.1)

    def notify_all(self) -> None:
        self._wakeups += 1
        self._condition.notify_all()

    def _notify_from_clock(self) -> None:
        with self._condition:
            self._condition.notify_all()


def _load_startup_manifest(
    backend: _KubernetesWorkerBackend,
    *,
    worker_key: str,
) -> dict[str, object]:
    manifest_path = sandbox_startup_manifest_path(
        backend.storage_root / f"workers/{worker_dir_name(worker_key)}",
    )
    return json.loads(manifest_path.read_text(encoding="utf-8"))


class _FakeApiError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__(status)
        self.status = status


_MAPPING_KEYS = {"annotations", "labels", "matchLabels", "selector", "stringData", "data"}
_MERGE_PATCH = "application/merge-patch+json"


def _encoded_secret_data(values: dict[str, str]) -> dict[str, str]:
    return {key: base64.b64encode(value.encode("utf-8")).decode("ascii") for key, value in values.items()}


def _json_merge_patch(target: object, patch: object) -> object:
    """Apply an RFC 7386 merge patch, as the API server does for ``application/merge-patch+json``: lists are replaced."""
    if not isinstance(patch, dict):
        return deepcopy(patch)
    merged = dict(target) if isinstance(target, dict) else {}
    for key, value in patch.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = _json_merge_patch(merged.get(key), value)
    return merged


def _strategic_merge_service(target: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Apply a strategic merge patch to a Service, whose ``spec.ports`` merge by ``port``: an omitted port stays."""
    merged = cast("dict[str, Any]", _json_merge_patch(target, patch))
    ports = {port["port"]: port for port in target["spec"]["ports"]}
    for port in patch["spec"]["ports"]:
        ports[port["port"]] = {**ports.get(port["port"], {}), **port}
    merged["spec"]["ports"] = list(ports.values())
    return merged


def _to_namespace(value: object, *, key: str | None = None) -> object:
    if key == "volumeMounts" and isinstance(value, list):
        return [
            SimpleNamespace(name=mount["name"], mount_path=mount["mountPath"], sub_path=mount.get("subPath"))
            for mount in value
        ]
    if isinstance(value, dict):
        if key in _MAPPING_KEYS:
            return deepcopy(value)
        return SimpleNamespace(
            **{
                ("volume_mounts" if item_key == "volumeMounts" else item_key): _to_namespace(item, key=item_key)
                for item_key, item in value.items()
            },
        )
    if isinstance(value, list):
        return [_to_namespace(item) for item in value]
    return value


class _FakeAppsApi:
    def __init__(self) -> None:
        self.deployments: dict[str, object] = {}
        self.replica_sets: dict[str, object] = {}
        self.read_names: list[str] = []
        self.created_bodies: list[dict[str, object]] = []
        self.patched_bodies: list[tuple[str, dict[str, object]]] = []
        self.deleted_names: list[str] = []
        self.deleted_propagation_policies: list[str | None] = []
        self.deleted_bodies: list[dict[str, Any] | None] = []
        self.list_label_selectors: list[str] = []
        self.raw_list_count = 0
        self.delete_read_lag_by_name: dict[str, int] = {}
        self._active_delete_read_lag_by_name: dict[str, int] = {}
        self._created_count = 0

    def read_namespaced_deployment(
        self,
        name: str,
        namespace: str,
        *,
        _request_timeout: float | None = None,
    ) -> object:
        _ = namespace
        self.read_names.append(name)
        deployment = self.deployments.get(name)
        if deployment is None:
            raise _FakeApiError(404)
        remaining_delete_reads = self._active_delete_read_lag_by_name.get(name)
        if remaining_delete_reads is not None:
            if remaining_delete_reads <= 0:
                self._active_delete_read_lag_by_name.pop(name, None)
                self.deployments.pop(name, None)
                raise _FakeApiError(404)
            self._active_delete_read_lag_by_name[name] = remaining_delete_reads - 1
        return deployment

    def create_namespaced_deployment(self, namespace: str, body: dict[str, object]) -> object:
        _ = namespace
        self.created_bodies.append(body)
        deployment = _to_namespace(body)
        deployment.metadata.deletion_timestamp = None
        deployment.metadata.generation = 1
        # Every object the API server creates gets a UID of its own, also one that reuses a deleted object's name.
        self._created_count += 1
        deployment.metadata.uid = f"{deployment.metadata.name}-uid-{self._created_count}"
        deployment.status = SimpleNamespace(ready_replicas=body["spec"]["replicas"], observed_generation=1)
        self._active_delete_read_lag_by_name.pop(deployment.metadata.name, None)
        self.deployments[deployment.metadata.name] = deployment
        return deployment

    def patch_namespaced_deployment(
        self,
        name: str,
        namespace: str,
        body: dict[str, object],
        **_kwargs: object,
    ) -> object:
        _ = namespace
        self.patched_bodies.append((name, body))
        deployment = self.deployments.get(name)
        if deployment is None:
            raise _FakeApiError(404)
        metadata = body.get("metadata")
        if isinstance(metadata, dict):
            annotations = metadata.get("annotations")
            if isinstance(annotations, dict):
                deployment.metadata.annotations = {
                    **dict(deployment.metadata.annotations or {}),
                    **annotations,
                }
        spec = body.get("spec")
        if isinstance(spec, dict) and "replicas" in spec and spec["replicas"] != deployment.spec.replicas:
            deployment.spec.replicas = spec["replicas"]
            deployment.status.ready_replicas = spec["replicas"]
        deployment.metadata.generation += 1
        deployment.status.observed_generation = deployment.metadata.generation
        return deployment

    def delete_namespaced_deployment(
        self,
        name: str,
        namespace: str,
        *,
        propagation_policy: str | None = None,
        body: dict[str, Any] | None = None,
    ) -> None:
        _ = namespace
        if body is not None and name in self.deployments:
            assert body["preconditions"]["uid"] == self.deployments[name].metadata.uid
        self.deleted_names.append(name)
        self.deleted_propagation_policies.append(propagation_policy)
        self.deleted_bodies.append(body)
        if self.delete_read_lag_by_name.get(name, 0) > 0:
            self._active_delete_read_lag_by_name[name] = self.delete_read_lag_by_name[name]
            return
        self.deployments.pop(name, None)

    def list_namespaced_deployment(
        self,
        namespace: str,
        *,
        label_selector: str,
        _preload_content: bool = True,
        _request_timeout: float | None = None,
        limit: int | None = None,
    ) -> object:
        _ = namespace
        if limit is not None:
            assert limit == 1
            assert _preload_content is False
            assert _request_timeout is not None
            assert 0.0 < _request_timeout <= 5.0
        self.list_label_selectors.append(label_selector)
        selectors: dict[str, str | None] = {}
        for expression in filter(None, (part.strip() for part in label_selector.split(","))):
            key, sep, value = expression.partition("=")
            selectors[key] = value if sep else None

        def matches_selector(deployment: object) -> bool:
            labels = deployment.metadata.labels
            return all(key in labels and (value is None or labels[key] == value) for key, value in selectors.items())

        deployments = [deployment for deployment in self.deployments.values() if matches_selector(deployment)]
        if _preload_content:
            return SimpleNamespace(items=deployments)
        self.raw_list_count += 1
        payload = {
            "items": [
                {
                    "metadata": {
                        "name": deployment.metadata.name,
                        "annotations": deployment.metadata.annotations,
                        "labels": deployment.metadata.labels,
                        "generation": deployment.metadata.generation,
                        "uid": deployment.metadata.uid,
                        # Set from the delete request until the object is gone, as for a foreground deletion.
                        "deletionTimestamp": "2026-01-01T00:00:00Z"
                        if deployment.metadata.name in self._active_delete_read_lag_by_name
                        else None,
                    },
                    "spec": {
                        "replicas": deployment.spec.replicas,
                        **(
                            {"template": {"metadata": {"annotations": deployment.spec.template.metadata.annotations}}}
                            if deployment.metadata.labels.get(SCRATCH_WORKER_LABEL) == "true"
                            else {}
                        ),
                    },
                    "status": {
                        "readyReplicas": deployment.status.ready_replicas,
                        "observedGeneration": deployment.status.observed_generation,
                    },
                }
                for deployment in deployments
            ],
        }
        return _FakeRawResponse(json.dumps(payload).encode())

    def list_namespaced_replica_set(self, namespace: str, **kwargs: object) -> _FakeRawResponse:
        return _absence_inventory(self.replica_sets, namespace, **kwargs)


class _FakeRawResponse:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.released = False

    def release_conn(self) -> None:
        self.released = True


def _absence_inventory(items: dict[str, object], namespace: str, **kwargs: object) -> _FakeRawResponse:
    assert namespace == "chat"
    assert kwargs["_preload_content"] is False
    assert 0.0 < kwargs["_request_timeout"] <= 5.0
    assert kwargs["limit"] == 1
    label, exact, worker_id = str(kwargs["label_selector"]).partition("=")
    assert label == "mindroom.ai/worker-id"
    matches = [
        item
        for item in items.values()
        if label in item.metadata.labels and (not exact or item.metadata.labels[label] == worker_id)
    ]
    if "field_selector" in kwargs:
        assert kwargs["field_selector"] == "status.phase!=Failed,status.phase!=Succeeded"
        matches = [item for item in matches if item.status.phase not in {"Failed", "Succeeded"}]
    return _FakeRawResponse(json.dumps({"items": [{}] if matches else []}).encode())


class _FakeCoreApi:
    def __init__(self) -> None:
        self.services: dict[str, object] = {}
        # Each Service as the API server stores it, which a patch merges into under its content type's rules.
        self._service_bodies: dict[str, dict[str, Any]] = {}
        self.secrets: dict[str, object] = {}
        self.pods: dict[str, object] = {}
        self.read_service_names: list[str] = []
        self.read_secret_names: list[str] = []
        self.created_bodies: list[dict[str, object]] = []
        self.created_secret_bodies: list[dict[str, object]] = []
        self.patched_secret_bodies: list[tuple[str, object]] = []
        self.deleted_secret_names: list[str] = []

    def list_namespaced_pod(self, namespace: str, **kwargs: object) -> _FakeRawResponse:
        return _absence_inventory(self.pods, namespace, **kwargs)

    def read_namespaced_service(self, name: str, namespace: str) -> object:
        _ = namespace
        self.read_service_names.append(name)
        service = self.services.get(name)
        if service is None:
            raise _FakeApiError(404)
        return service

    def create_namespaced_service(self, namespace: str, body: dict[str, object]) -> object:
        _ = namespace
        self.created_bodies.append(body)
        return self._store_service(body["metadata"]["name"], deepcopy(body))

    def patch_namespaced_service(
        self,
        name: str,
        namespace: str,
        body: dict[str, Any],
        *,
        _content_type: str | None = None,
    ) -> object:
        """Patch as the client does: a mapping is a strategic merge patch unless the caller names a merge patch."""
        _ = namespace
        merge = _json_merge_patch if _content_type == _MERGE_PATCH else _strategic_merge_service
        return self._store_service(name, cast("dict[str, Any]", merge(self._service_bodies[name], body)))

    def _store_service(self, name: str, body: dict[str, Any]) -> object:
        self._service_bodies[name] = body
        self.services[name] = _to_namespace(body)
        return self.services[name]

    def delete_namespaced_service(self, name: str, namespace: str) -> None:
        _ = namespace
        self.services.pop(name, None)
        self._service_bodies.pop(name, None)

    def read_namespaced_secret(self, name: str, namespace: str) -> object:
        _ = namespace
        self.read_secret_names.append(name)
        secret = self.secrets.get(name)
        if secret is None:
            raise _FakeApiError(404)
        return secret

    def create_namespaced_secret(self, namespace: str, body: dict[str, object]) -> object:
        _ = namespace
        self.created_secret_bodies.append(body)
        string_data = body.get("stringData")
        data = body.get("data")
        secret = _to_namespace(body)
        secret.data = _encoded_secret_data(string_data) if isinstance(string_data, dict) else {}
        if isinstance(data, dict):
            secret.data.update(data)
        secret.stringData = {}
        self.secrets[secret.metadata.name] = secret
        return secret

    def patch_namespaced_secret(self, name: str, namespace: str, body: dict[str, object], **kwargs: object) -> object:
        del namespace
        # A strategic merge patch would merge ownerReferences by uid instead of replacing them.
        assert kwargs == {"_content_type": "application/merge-patch+json"}
        self.patched_secret_bodies.append((name, body))
        secret = self.secrets.get(name)
        if secret is None:
            raise _FakeApiError(404)
        string_data = body.get("stringData")
        if isinstance(string_data, dict):
            current_data = dict(secret.data or {})
            current_data.update(_encoded_secret_data(string_data))
            secret.data = current_data
            secret.stringData = {}
        data = body.get("data")
        if isinstance(data, dict):
            current_data = dict(secret.data or {})
            for key, value in data.items():
                if value is None:
                    current_data.pop(key, None)
                else:
                    current_data[key] = value
            secret.data = current_data
        return secret

    def delete_namespaced_secret(self, name: str, namespace: str) -> None:
        _ = namespace
        self.deleted_secret_names.append(name)
        self.secrets.pop(name, None)

    def read_namespaced_pod(self, name: str, namespace: str) -> object:
        _ = namespace
        pod = self.pods.get(name)
        if pod is None:
            raise _FakeApiError(404)
        return pod


def test_kubernetes_deployment_snapshot_tolerates_missing_status() -> None:
    """A Deployment read before the controller writes status is unready, not fatal."""
    payload = {
        "metadata": {"name": "mindroom-worker", "labels": {}},
        "spec": {"replicas": 1},
    }

    snapshot = kubernetes_resources_module._deployment_snapshot(payload)

    assert snapshot.status.ready_replicas is None
    assert snapshot.status.observed_generation is None


def test_kubernetes_deployment_snapshot_tolerates_missing_labels() -> None:
    """A Deployment listed without labels carries no mark; their absence must not fail the pass."""
    payload = {
        "metadata": {"name": "mindroom-worker"},
        "spec": {"replicas": 1},
        "status": {},
    }

    assert kubernetes_resources_module._deployment_snapshot(payload).metadata.labels == {}


def test_kubernetes_deployment_snapshot_rejects_non_object_status() -> None:
    """A structurally wrong status is still a malformed payload."""
    payload = {
        "metadata": {"name": "mindroom-worker", "labels": {}},
        "spec": {"replicas": 1},
        "status": "ready",
    }

    with pytest.raises(WorkerBackendError, match="non-object status"):
        kubernetes_resources_module._deployment_snapshot(payload)


def test_script_recovery_contract_survives_image_upgrade() -> None:
    """A compatible main-image rollout does not invalidate a live script worker."""
    backend, _apps, _core = _backend()
    initial = backend.script_recovery_signature()
    backend.config = replace(
        backend.config,
        image="mindroom:upgraded",
        image_pull_policy="Always",
        image_pull_secrets=("private-registry-pull",),
    )

    assert backend.script_recovery_signature() == initial


@pytest.mark.parametrize("release_id", [None, "c" * 32], ids=["ssh-off", "ssh-on"])
def test_script_recovery_contract_matches_the_digest_before_tailnet_ssh(release_id: str | None) -> None:
    """The SSH-only label must not invalidate existing background script workers on upgrade."""
    backend, _apps, _core = _backend(tailnet_ssh_release_id=release_id)
    main_payload = backend._script_recovery_payload()
    main_config = main_payload["config"]
    assert isinstance(main_config, dict)
    main_config.pop("tailnet_ssh_release_id", None)
    main_digest = hashlib.sha256(json.dumps(main_payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    assert backend.script_recovery_signature() == main_digest


def test_script_recovery_contract_rejects_a_runtime_class_change() -> None:
    """Existing scripts cannot cross a RuntimeClass boundary."""
    backend, _apps, _core = _backend()
    initial_signature = backend.script_recovery_signature()

    backend.config = replace(backend.config, runtime_class_name="sandboxed")

    assert backend.script_recovery_signature() != initial_signature
    assert backend._script_recovery_payload()["config"]["runtime_class_name"] == "sandboxed"


@pytest.mark.parametrize(
    "change",
    [
        {"extra_env": {"SCRIPT_ACCESS": "changed"}},
        {"storage_mount_path": "/changed/workspace"},
        {"enable_service_links": True},
    ],
)
def test_script_recovery_contract_rejects_changed_worker_authority(change: dict[str, object]) -> None:
    """Changed worker environment, mounts or network exposure cannot inherit old authority."""
    backend, _apps, _core = _backend()
    initial = backend.script_recovery_signature()
    backend.config = replace(backend.config, **change)

    assert backend.script_recovery_signature() != initial


def test_script_recovery_contract_rejects_rotated_worker_authentication() -> None:
    """A new primary token cannot silently adopt a worker still using the old token."""
    backend, _apps, _core = _backend()
    initial = backend.script_recovery_signature()
    backend.auth_token = "rotated-worker-auth"  # noqa: S105

    assert backend.script_recovery_signature() != initial
    assert "rotated-worker-auth" not in backend.script_recovery_signature()


def test_script_recovery_contract_ignores_credentials_encryption_key() -> None:
    """Workers hold no credential encryption key, so rotating it leaves script worker authority unchanged."""
    backend, _apps, _core = _backend()
    backend.runtime_paths = replace(backend.runtime_paths, process_env={CREDENTIALS_ENCRYPTION_KEY_ENV: "old-material"})
    initial = backend.script_recovery_signature()
    backend.runtime_paths = replace(backend.runtime_paths, process_env={CREDENTIALS_ENCRYPTION_KEY_ENV: "new-material"})

    assert backend.script_recovery_signature() == initial


def test_script_recovery_contract_ignores_user_resource_overrides() -> None:
    """Per-user main-worker resources are pod resources, not script recovery authority."""
    backend, _apps, _core = _backend()
    initial = backend.script_recovery_signature()
    backend.config = replace(backend.config, user_resources={"@alice:example.org": {"limits": {"memory": "4Gi"}}})

    assert backend.script_recovery_signature() == initial


def test_script_recovery_resources_track_only_the_selected_profile() -> None:
    """Recovery compares the run's pod resources without binding unrelated profiles."""
    profiles = {
        "small": {
            "requests": {"cpu": "100m", "memory": "128Mi"},
            "limits": {"cpu": "500m", "memory": "512Mi"},
        },
        "standard": {
            "requests": {"cpu": "200m", "memory": "512Mi"},
            "limits": {"cpu": "1", "memory": "2Gi"},
        },
        "large": {
            "requests": {"cpu": "500m", "memory": "2Gi"},
            "limits": {"cpu": "2", "memory": "8Gi"},
        },
    }
    backend, _apps, _core = _backend(script_resource_profiles=profiles)
    backend_signature = backend.script_recovery_signature()
    initial = backend.script_resource_recovery_authority("standard")
    legacy_resources = backend.script_resource_recovery_authority(None)
    backend.config = replace(
        backend.config,
        resource_requests={"cpu": "300m", "memory": "768Mi"},
        resource_limits={"cpu": "1500m", "memory": "3Gi"},
    )
    assert backend.script_recovery_signature() == backend_signature
    assert backend.script_resource_recovery_authority("standard") == initial
    assert backend.script_resource_recovery_authority(None) != legacy_resources

    unrelated = deepcopy(profiles)
    unrelated["large"]["limits"]["cpu"] = "4"
    backend.config = replace(backend.config, script_resource_profiles=unrelated)
    assert backend.script_resource_recovery_authority("standard") == initial

    selected = deepcopy(unrelated)
    selected["standard"]["limits"]["cpu"] = "1500m"
    backend.config = replace(backend.config, script_resource_profiles=selected)
    assert backend.script_resource_recovery_authority("standard") != initial


# The applied launch each test backend reads, standing in for its runtime's applied config; None means none yet.
_BACKEND_LAUNCHES: weakref.WeakKeyDictionary[_KubernetesWorkerBackend, WorkerLaunchConfig | None] = (
    weakref.WeakKeyDictionary()
)


def _launch(
    runtime_paths: RuntimePaths,
    *,
    applied_config: Config | None = None,
    tool_validation_snapshot: dict[str, dict[str, object]] | None = None,
    worker_grantable_credentials: frozenset[str] | None = None,
) -> WorkerLaunchConfig:
    """Build the launch of ``applied_config``, else of the config at ``runtime_paths``, else of an empty config."""
    config = applied_config
    if config is None:
        config = load_config(runtime_paths) if runtime_paths.config_path.exists() else Config()
    if worker_grantable_credentials is not None:
        config = config.model_copy(
            update={
                "defaults": config.defaults.model_copy(
                    update={"worker_grantable_credentials": sorted(worker_grantable_credentials)},
                ),
            },
        )
    return _build_worker_launch_config(
        config,
        tool_validation_snapshot=deepcopy(tool_validation_snapshot or _TEST_TOOL_VALIDATION_SNAPSHOT),
    )


def _launch_of(backend: _KubernetesWorkerBackend) -> WorkerLaunchConfig:
    launch = _BACKEND_LAUNCHES[backend]
    if launch is None:
        msg = "Dedicated workers need the applied config, and none is available yet."
        raise WorkerBackendError(msg)
    return launch


def _spec(
    worker_key: str,
    *,
    private_agent_names: frozenset[str] | None = None,
    mirror_grantable_credentials: bool = True,
    state_scope_worker_key: str | None = None,
    resource_profile: ScriptResourceProfileName | None = None,
) -> WorkerSpec:
    """Return one worker request; the backend provisions it from the launch applied when it holds the worker's lock."""
    return WorkerSpec(
        worker_key,
        private_agent_names=private_agent_names,
        mirror_grantable_credentials=mirror_grantable_credentials,
        state_scope_worker_key=state_scope_worker_key,
        resource_profile=resource_profile,
    )


@cache
def _default_storage_root() -> Path:
    """Share one storage root across default backends, as their contract hashes expect, outside the checkout."""
    return Path(tempfile.mkdtemp())


def _backend(
    *,
    idle_timeout_seconds: float = 60.0,
    worker_port: int = 8766,
    storage_subpath_prefix: str = "workers",
    storage_mount_path: str = "/app/worker",
    node_name: str | None = None,
    colocate_with_control_plane_node: bool = False,
    name_prefix: str = "mindroom-worker",
    owner_deployment_name: str | None = None,
    runtime_paths: RuntimePaths | None = None,
    tool_validation_snapshot: dict[str, dict[str, object]] | None = None,
    worker_grantable_credentials: frozenset[str] | None = None,
    resource_requests: dict[str, str] | None = None,
    resource_limits: dict[str, str] | None = None,
    script_resource_profiles: dict[str, dict[str, dict[str, str]]] | None = None,
    default_script_resource_profile: str = "small",
    extra_env: dict[str, str] | None = None,
    extra_annotations: dict[str, str] | None = None,
    enable_service_links: bool = False,
    auth_secret_name: str | None = None,
    reconcile_pod_templates: bool = True,
    seccomp_profile: _WorkerSeccompProfile | None = None,
    runtime_class_name: str | None = None,
    runtime_class_preserves_inodes: bool = False,
    applied_config: Config | None = None,
    tmp_size_limit: str | None = None,
    user_resources: dict[str, dict[str, dict[str, str]]] | None = None,
    image_pull_secrets: tuple[str, ...] = (),
    image_pull_policy: str = "IfNotPresent",
    named_worker_idle_timeout_seconds: float = 600.0,
    named_worker_max_age_seconds: float = 14400.0,
    extra_containers: tuple[dict[str, object], ...] = (),
    extra_volumes: tuple[dict[str, object], ...] = (),
    tailnet_ssh_release_id: str | None = None,
) -> tuple[_KubernetesWorkerBackend, _FakeAppsApi, _FakeCoreApi]:
    profile_config: dict[str, object] = {}
    if script_resource_profiles is not None:
        profile_config = {
            "script_resource_profiles": script_resource_profiles,
            "default_script_resource_profile": default_script_resource_profile,
        }
    config = KubernetesWorkerBackendConfig(
        namespace="chat",
        image="ghcr.io/mindroom-ai/mindroom:latest",
        image_pull_policy=image_pull_policy,
        worker_port=worker_port,
        service_account_name="mindroom-worker",
        storage_pvc_name="mindroom-storage",
        storage_mount_path=storage_mount_path,
        storage_subpath_prefix=storage_subpath_prefix,
        idle_timeout_seconds=idle_timeout_seconds,
        ready_timeout_seconds=5.0,
        name_prefix=name_prefix,
        node_name=node_name,
        colocate_with_control_plane_node=colocate_with_control_plane_node,
        extra_env=extra_env or {},
        extra_labels={"mindroom.ai/tenant": "test"},
        extra_annotations=extra_annotations or {},
        owner_deployment_name=owner_deployment_name,
        resource_requests=resource_requests if resource_requests is not None else {"memory": "256Mi", "cpu": "100m"},
        resource_limits=resource_limits if resource_limits is not None else {"memory": "1Gi", "cpu": "500m"},
        **profile_config,
        enable_service_links=enable_service_links,
        auth_secret_name=auth_secret_name,
        reconcile_pod_templates=reconcile_pod_templates,
        seccomp_profile=seccomp_profile,
        runtime_class_name=runtime_class_name,
        runtime_class_preserves_inodes=runtime_class_preserves_inodes,
        tmp_size_limit=tmp_size_limit,
        user_resources=user_resources or {},
        image_pull_secrets=image_pull_secrets,
        named_worker_idle_timeout_seconds=named_worker_idle_timeout_seconds,
        named_worker_max_age_seconds=named_worker_max_age_seconds,
        extra_containers=extra_containers,
        extra_volumes=extra_volumes,
        tailnet_ssh_release_id=tailnet_ssh_release_id,
    )
    resolved_runtime_paths = runtime_paths or resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=_default_storage_root(),
    )
    backend = _KubernetesWorkerBackend(
        runtime_paths=resolved_runtime_paths,
        config=config,
        auth_token=_TEST_AUTH_TOKEN,
        storage_root=resolved_runtime_paths.storage_root,
        current_launch=lambda: _launch_of(backend),
    )
    _BACKEND_LAUNCHES[backend] = _launch(
        resolved_runtime_paths,
        applied_config=applied_config,
        tool_validation_snapshot=tool_validation_snapshot,
        worker_grantable_credentials=worker_grantable_credentials,
    )
    apps_api = _FakeAppsApi()
    core_api = _FakeCoreApi()
    if auth_secret_name is not None:
        core_api.secrets[auth_secret_name] = SimpleNamespace(
            metadata=SimpleNamespace(
                name=auth_secret_name,
                annotations={},
                labels={},
                generation=1,
                uid=f"{auth_secret_name}-uid",
            ),
            stringData={},
            data={},
        )
    backend._resources.apps_api = apps_api
    backend._resources.core_api = core_api
    backend._resources.api_exception_cls = _FakeApiError
    if owner_deployment_name is not None:
        apps_api.deployments[owner_deployment_name] = SimpleNamespace(
            metadata=SimpleNamespace(
                name=owner_deployment_name,
                annotations={},
                labels={},
                generation=1,
                uid=f"{owner_deployment_name}-uid",
            ),
            spec=SimpleNamespace(replicas=1),
            status=SimpleNamespace(ready_replicas=1, observed_generation=1),
        )
    _answer_worker_health(backend, lambda: WORKER_PROTOCOL_VERSION)
    return backend, apps_api, core_api


def _answer_worker_health(backend: _KubernetesWorkerBackend, protocol: Callable[[], object]) -> list[str]:
    """Answer each health read through a worker Service with ``protocol()``, recording the workers read."""
    reads: list[str] = []

    def _read(_self: object, worker_id: str, *, timeout_seconds: float) -> httpx.Response:
        assert timeout_seconds > 0
        reads.append(worker_id)
        return httpx.Response(
            200,
            json={"status": "ok", "mindroom_version": "test", "worker_protocol": protocol()},
        )

    backend._resources.read_worker_health = MethodType(_read, backend._resources)
    return reads


def _install_real_elapsed_wait_for_ready(
    backend: _KubernetesWorkerBackend,
    *,
    ready_after_seconds: float,
    ready_gate: threading.Event | None = None,
    poll_interval_seconds: float = 0.01,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    on_iteration: Callable[[float], None] | None = None,
) -> None:
    object.__setattr__(
        backend.config,
        "ready_timeout_seconds",
        max(backend.config.ready_timeout_seconds, ready_after_seconds + 1.0),
    )

    def _ready(
        self: object,
        deployment_name: str,
        *,
        timeout_seconds: float,
        deployment_ready_fn: object,
        on_poll_tick: Callable[[], None] | None = None,
    ) -> object:
        del deployment_ready_fn
        started_at = monotonic()
        deadline = started_at + timeout_seconds
        while True:
            elapsed_seconds = monotonic() - started_at
            if on_iteration is not None:
                on_iteration(elapsed_seconds)
            if elapsed_seconds >= ready_after_seconds and (ready_gate is None or ready_gate.is_set()):
                deployment = self.read_deployment(deployment_name)
                assert deployment is not None
                return deployment
            assert monotonic() < deadline
            if on_poll_tick is not None:
                on_poll_tick()
            sleep(poll_interval_seconds)

    backend._resources.wait_for_ready = MethodType(_ready, backend._resources)


def test_kubernetes_backend_loads_kubeconfig_from_runtime_env_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Primary client loading must use the same runtime KUBECONFIG selection as cleanup locators."""
    kubeconfig_path = tmp_path / "cluster.yaml"
    kubeconfig_path.write_text("apiVersion: v1\ncurrent-context: test\n", encoding="utf-8")
    env_path = tmp_path / ".env"
    env_path.write_text(f"KUBECONFIG={kubeconfig_path}\n", encoding="utf-8")
    runtime_paths = RuntimePaths(
        config_path=tmp_path / "config.yaml",
        config_dir=tmp_path,
        env_path=env_path,
        storage_root=tmp_path / "storage",
        control_state_root=tmp_path / "control",
        process_env={},
        env_file_values={"KUBECONFIG": str(kubeconfig_path)},
    )
    backend, _apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    resources = backend._resources
    resources.apps_api = None
    resources.core_api = None
    resources.api_exception_cls = None
    kubernetes_config = SimpleNamespace(
        load_incluster_config=MagicMock(side_effect=RuntimeError("not in cluster")),
        load_kube_config=MagicMock(),
    )
    modules = {
        "kubernetes.config": kubernetes_config,
        "kubernetes.client": SimpleNamespace(AppsV1Api=MagicMock(), CoreV1Api=MagicMock()),
        "kubernetes.client.exceptions": SimpleNamespace(ApiException=_FakeApiError),
    }
    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda module_name: modules[module_name],
    )

    resources._load_clients()

    kubernetes_config.load_kube_config.assert_called_once_with(config_file=str(kubeconfig_path.resolve()))


def test_kubernetes_backend_ensures_worker_service_deployment_and_auth_secret(tmp_path: Path) -> None:  # noqa: PLR0915
    """Ensuring one worker should create runtime resources on shared storage."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(
        runtime_paths=runtime_paths,
        owner_deployment_name="mindroom-demo",
    )
    worker_key = _TEST_SCOPED_WORKER_KEY_A

    handle = backend.ensure_worker(_spec(worker_key), now=10.0)

    assert handle.worker_key == worker_key
    assert handle.auth_token == worker_auth_token(_TEST_AUTH_TOKEN, worker_key)
    assert handle.auth_token != _TEST_AUTH_TOKEN
    assert handle.backend_name == "kubernetes"
    assert handle.endpoint.endswith("/api/sandbox-runner/execute")
    assert handle.debug_metadata["namespace"] == "chat"
    assert handle.debug_metadata["state_subpath"] == f"workers/{worker_dir_name(worker_key)}"
    assert handle.debug_metadata["service_name"] == handle.worker_id
    assert handle.status == "ready"

    assert len(core_api.created_bodies) == 1
    assert len(core_api.created_secret_bodies) == 1
    assert len(apps_api.created_bodies) == 1
    auth_secret = core_api.created_secret_bodies[0]
    deployment = apps_api.created_bodies[0]
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    env_by_name = {env["name"]: env for env in container["env"]}
    env_values = {env["name"]: env.get("value") for env in container["env"]}
    env_names = set(env_values)
    token_env = env_by_name["MINDROOM_SANDBOX_PROXY_TOKEN"]
    assert "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY" in env_names
    assert "MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT" in env_names
    assert "MINDROOM_STORAGE_PATH" in env_names
    assert "MINDROOM_SANDBOX_STARTUP_MANIFEST_PATH" in env_names
    assert "MINDROOM_SANDBOX_SHARED_STORAGE_ROOT" not in env_names
    # The runner must resolve executables from the image, not the worker-writable venv.
    assert "VIRTUAL_ENV" not in env_names
    assert "PATH" not in env_names
    assert "MINDROOM_SHARED_CREDENTIALS_PATH" in env_names
    assert token_env == {
        "name": "MINDROOM_SANDBOX_PROXY_TOKEN",
        "valueFrom": {
            "secretKeyRef": {
                "name": handle.worker_id,
                "key": "MINDROOM_SANDBOX_PROXY_TOKEN",
            },
        },
    }
    assert auth_secret["metadata"]["name"] == handle.worker_id
    assert auth_secret["stringData"] == {"MINDROOM_SANDBOX_PROXY_TOKEN": handle.auth_token}
    assert handle.auth_token not in json.dumps(deployment)
    assert deployment["spec"]["template"]["metadata"]["annotations"][_ANNOTATION_RUNNER_TOKEN_HASH]
    assert deployment["spec"]["template"]["metadata"]["annotations"][_ANNOTATION_RUNNER_TOKEN_HASH] != handle.auth_token
    assert env_values["MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE"] == "forkserver"
    assert env_values["MINDROOM_SANDBOX_RUNNER_PORT"] == "8766"
    manifest_path = env_values["MINDROOM_SANDBOX_STARTUP_MANIFEST_PATH"]
    assert manifest_path is not None
    startup_manifest = _load_startup_manifest(backend, worker_key=worker_key)
    validation_snapshot = startup_manifest["tool_validation_snapshot"]
    assert validation_snapshot == _TEST_TOOL_VALIDATION_SNAPSHOT
    expected_dedicated_root = f"/app/worker/workers/{worker_dir_name(worker_key)}"
    assert manifest_path == f"{expected_dedicated_root}/.runtime/startup_manifest.json"
    committed_runtime = deserialize_runtime_paths(startup_manifest["runtime_paths"])
    assert env_values["MINDROOM_STORAGE_PATH"] == expected_dedicated_root
    assert env_values["MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT"] == expected_dedicated_root
    assert env_values["HOME"] == expected_dedicated_root
    assert env_values["MINDROOM_SHARED_CREDENTIALS_PATH"] == f"{expected_dedicated_root}/.shared_credentials"
    assert committed_runtime.storage_root == Path(expected_dedicated_root)
    assert committed_runtime.env_value("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY") == worker_key
    assert committed_runtime.env_value("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT") == expected_dedicated_root
    assert (
        deployment["spec"]["template"]["spec"]["volumes"][0]["persistentVolumeClaim"]["claimName"] == "mindroom-storage"
    )
    assert deployment["metadata"]["labels"]["mindroom.ai/tenant"] == "test"
    assert deployment["metadata"]["ownerReferences"] == [
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "name": "mindroom-demo",
            "uid": "mindroom-demo-uid",
            "controller": False,
            "blockOwnerDeletion": False,
        },
    ]
    assert core_api.created_bodies[0]["metadata"]["ownerReferences"] == [
        {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "name": "mindroom-demo",
            "uid": "mindroom-demo-uid",
            "controller": False,
            "blockOwnerDeletion": False,
        },
    ]
    assert auth_secret["metadata"]["ownerReferences"] == core_api.created_bodies[0]["metadata"]["ownerReferences"]
    template_annotations = deployment["spec"]["template"]["metadata"]["annotations"]
    assert set(template_annotations) == {
        _ANNOTATION_RUNNER_TOKEN_HASH,
        _ANNOTATION_STARTUP_MANIFEST_HASH,
        ANNOTATION_WORKER_KEY,
    }
    assert template_annotations[ANNOTATION_WORKER_KEY] == worker_key
    assert template_annotations[_ANNOTATION_RUNNER_TOKEN_HASH] == kubernetes_resources_module._worker_auth_token_hash(
        _TEST_AUTH_TOKEN,
        worker_key,
    )
    assert template_annotations[_ANNOTATION_STARTUP_MANIFEST_HASH] == startup_manifest_sha256(
        committed_runtime,
        tool_validation_snapshot=_TEST_TOOL_VALIDATION_SNAPSHOT,
        public_runtime=True,
        eager_setup_plugins=[],
    )
    assert deployment["spec"]["template"]["spec"]["securityContext"] == {
        "runAsUser": 1000,
        "runAsGroup": 1000,
        "fsGroup": 1000,
        "runAsNonRoot": True,
        "fsGroupChangePolicy": "OnRootMismatch",
        "seccompProfile": {"type": "RuntimeDefault"},
    }
    assert container["securityContext"] == {
        "allowPrivilegeEscalation": False,
        "readOnlyRootFilesystem": True,
        "capabilities": {"drop": ["ALL"]},
    }
    assert container["resources"]["requests"] == {"memory": "256Mi", "cpu": "100m"}
    assert container["resources"]["limits"] == {"memory": "1Gi", "cpu": "500m"}
    assert deployment["spec"]["template"]["spec"]["automountServiceAccountToken"] is False
    assert deployment["spec"]["template"]["spec"]["enableServiceLinks"] is False
    assert container["startupProbe"] == {
        "httpGet": {"path": "/healthz", "port": "api"},
        "periodSeconds": 5,
        "failureThreshold": 60,
    }


def test_kubernetes_worker_runs_the_sandbox_runner_under_tini(tmp_path: Path) -> None:
    """A container command replaces the image entrypoint, so tini must stay PID 1 to reap orphaned command children."""
    backend, apps_api, _core_api = _backend(
        runtime_paths=resolve_primary_runtime_paths(
            config_path=Path("config.yaml"),
            storage_path=tmp_path / "mindroom-test-storage",
        ),
    )

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    container = apps_api.created_bodies[0]["spec"]["template"]["spec"]["containers"][0]
    assert container["command"] == ["tini", "--", "/app/run-sandbox-runner.sh"]


def test_kubernetes_worker_tmp_has_an_eviction_size_limit(tmp_path: Path) -> None:
    """Tool code writing past 1 GiB to /tmp gets its own pod evicted instead of filling the node's ephemeral storage."""
    backend, apps_api, _core_api = _backend(
        runtime_paths=resolve_primary_runtime_paths(
            config_path=Path("config.yaml"),
            storage_path=tmp_path / "mindroom-test-storage",
        ),
    )

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    pod_spec = apps_api.created_bodies[0]["spec"]["template"]["spec"]
    volumes = {volume["name"]: volume for volume in pod_spec["volumes"]}
    assert volumes["worker-tmp"] == {"name": "worker-tmp", "emptyDir": {"sizeLimit": "1Gi"}}
    assert {"name": "worker-tmp", "mountPath": "/tmp"} in pod_spec["containers"][0]["volumeMounts"]  # noqa: S108
    assert pod_spec["containers"][0]["securityContext"]["readOnlyRootFilesystem"] is True


@pytest.mark.parametrize("request_override", [None, "2Gi"])
def test_kubernetes_worker_tmp_size_limit_also_sizes_container_ephemeral_storage(
    tmp_path: Path,
    request_override: str | None,
) -> None:
    """A configured /tmp size must not be undercut by a cluster-default container ephemeral-storage limit."""
    backend, apps_api, _core_api = _backend(
        runtime_paths=resolve_primary_runtime_paths(
            config_path=Path("config.yaml"),
            storage_path=tmp_path / "mindroom-test-storage",
        ),
        tmp_size_limit="50G",
    )
    if request_override is not None:
        initial = backend.script_recovery_signature()
        backend.config = backend._resources.config = replace(backend.config, ephemeral_storage_request=request_override)
        assert backend.script_recovery_signature() == initial

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    pod_spec = apps_api.created_bodies[0]["spec"]["template"]["spec"]
    volumes = {volume["name"]: volume for volume in pod_spec["volumes"]}
    assert volumes["worker-tmp"] == {"name": "worker-tmp", "emptyDir": {"sizeLimit": "50G"}}
    resources = pod_spec["containers"][0]["resources"]
    assert resources["requests"] == {"memory": "256Mi", "cpu": "100m", "ephemeral-storage": request_override or "50G"}
    assert resources["limits"] == {"memory": "1Gi", "cpu": "500m", "ephemeral-storage": "50G"}


def test_kubernetes_worker_exposes_container_resource_limits_via_downward_api(tmp_path: Path) -> None:
    """Worker containers carry only the two Kubernetes downward-API limit refs; startup manifests carry none of the seven."""
    backend, apps_api, _core_api = _backend(
        runtime_paths=resolve_primary_runtime_paths(
            config_path=Path("config.yaml"),
            storage_path=tmp_path / "mindroom-test-storage",
            process_env={
                "MINDROOM_KUBERNETES_POD_CPU_LIMIT": "2",
                "MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES": "4294967296",
            },
        ),
    )

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    env = apps_api.created_bodies[0]["spec"]["template"]["spec"]["containers"][0]["env"]
    env_names = [entry["name"] for entry in env]
    assert len(env_names) == len(set(env_names))
    env_by_name = {entry["name"]: entry for entry in env}
    assert env_by_name["MINDROOM_KUBERNETES_POD_CPU_LIMIT"] == {
        "name": "MINDROOM_KUBERNETES_POD_CPU_LIMIT",
        "valueFrom": {
            "resourceFieldRef": {
                "containerName": "sandbox-runner",
                "resource": "limits.cpu",
                "divisor": "1",
            },
        },
    }
    assert env_by_name["MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES"] == {
        "name": "MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES",
        "valueFrom": {
            "resourceFieldRef": {
                "containerName": "sandbox-runner",
                "resource": "limits.memory",
                "divisor": "1",
            },
        },
    }
    tool_limit_names = (
        "MINDROOM_WORKER_CPUS",
        "MINDROOM_WORKER_MEMORY_BYTES",
        "OMP_NUM_THREADS",
        "PYTHON_CPU_COUNT",
        "PYTEST_XDIST_AUTO_NUM_WORKERS",
    )
    for name in tool_limit_names:
        assert name not in env_by_name
    committed_runtime = deserialize_runtime_paths(
        _load_startup_manifest(backend, worker_key=_TEST_SCOPED_WORKER_KEY_A)["runtime_paths"],
    )
    all_seven = (
        "MINDROOM_KUBERNETES_POD_CPU_LIMIT",
        "MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES",
        *tool_limit_names,
    )
    for name in all_seven:
        assert name not in committed_runtime.process_env
        assert name not in committed_runtime.env_file_values


def test_kubernetes_worker_extra_env_overrides_downward_api_resource_limits(tmp_path: Path) -> None:
    """Operator extra-env may pass tool limit overrides alongside the two Kubernetes downward-API markers."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    default_backend, default_apps_api, _ = _backend(runtime_paths=runtime_paths)
    default_backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    override_backend, override_apps_api, _ = _backend(
        runtime_paths=runtime_paths,
        extra_env={
            "MINDROOM_KUBERNETES_POD_CPU_LIMIT": "99",
            "MINDROOM_WORKER_CPUS": "2",
            "OMP_NUM_THREADS": "2",
        },
    )
    override_backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    env = override_apps_api.created_bodies[0]["spec"]["template"]["spec"]["containers"][0]["env"]
    assert [entry for entry in env if entry["name"] == "MINDROOM_KUBERNETES_POD_CPU_LIMIT"] == [
        {
            "name": "MINDROOM_KUBERNETES_POD_CPU_LIMIT",
            "valueFrom": {
                "resourceFieldRef": {
                    "containerName": "sandbox-runner",
                    "resource": "limits.cpu",
                    "divisor": "1",
                },
            },
        },
    ]
    assert [entry for entry in env if entry["name"] == "MINDROOM_WORKER_CPUS"] == [
        {"name": "MINDROOM_WORKER_CPUS", "value": "2"},
    ]
    assert [entry for entry in env if entry["name"] == "OMP_NUM_THREADS"] == [
        {"name": "OMP_NUM_THREADS", "value": "2"},
    ]
    env_by_name = {entry["name"]: entry for entry in env}
    assert env_by_name["MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES"] == {
        "name": "MINDROOM_KUBERNETES_POD_MEMORY_LIMIT_BYTES",
        "valueFrom": {
            "resourceFieldRef": {
                "containerName": "sandbox-runner",
                "resource": "limits.memory",
                "divisor": "1",
            },
        },
    }
    assert "MINDROOM_WORKER_MEMORY_BYTES" not in env_by_name
    assert "PYTHON_CPU_COUNT" not in env_by_name
    assert "PYTEST_XDIST_AUTO_NUM_WORKERS" not in env_by_name
    assert (
        override_apps_api.created_bodies[0]["metadata"]["annotations"][ANNOTATION_TEMPLATE_HASH]
        != default_apps_api.created_bodies[0]["metadata"]["annotations"][ANNOTATION_TEMPLATE_HASH]
    )


def test_kubernetes_worker_localhost_seccomp_applies_only_to_main_container(tmp_path: Path) -> None:
    """A browser-compatible Localhost profile must not broaden pod-level or helper-container policy."""
    profile: _WorkerSeccompProfile = {"type": "Localhost", "localhostProfile": "profiles/worker-computer.json"}
    backend, apps_api, _core_api = _backend(
        runtime_paths=resolve_primary_runtime_paths(
            config_path=Path("config.yaml"),
            storage_path=tmp_path / "mindroom-test-storage",
        ),
        seccomp_profile=profile,
    )

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    pod_spec = apps_api.created_bodies[0]["spec"]["template"]["spec"]
    assert pod_spec["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}
    assert pod_spec["containers"][0]["securityContext"] == {
        "allowPrivilegeEscalation": False,
        "readOnlyRootFilesystem": True,
        "capabilities": {"drop": ["ALL"]},
        "seccompProfile": profile,
    }


def test_kubernetes_worker_runtime_class_preserves_sandbox_security_context(tmp_path: Path) -> None:
    """A RuntimeClass selects the pod runtime without weakening the existing sandbox settings."""
    backend, apps_api, _core_api = _backend(
        runtime_paths=resolve_primary_runtime_paths(
            config_path=Path("config.yaml"),
            storage_path=tmp_path / "mindroom-test-storage",
        ),
        runtime_class_name="sandboxed",
    )

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    pod_spec = apps_api.created_bodies[0]["spec"]["template"]["spec"]
    assert pod_spec["runtimeClassName"] == "sandboxed"
    assert pod_spec["securityContext"]["seccompProfile"] == {"type": "RuntimeDefault"}
    assert pod_spec["containers"][0]["securityContext"] == {
        "allowPrivilegeEscalation": False,
        "readOnlyRootFilesystem": True,
        "capabilities": {"drop": ["ALL"]},
    }


def test_kubernetes_worker_omits_runtime_class_when_unset(tmp_path: Path) -> None:
    """The default pod template stays byte-compatible when no RuntimeClass is selected."""
    backend, apps_api, _core_api = _backend(
        runtime_paths=resolve_primary_runtime_paths(
            config_path=Path("config.yaml"),
            storage_path=tmp_path / "mindroom-test-storage",
        ),
    )

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert "runtimeClassName" not in apps_api.created_bodies[0]["spec"]["template"]["spec"]


def test_alternate_image_only_changes_the_selected_empty_worker(tmp_path: Path) -> None:
    """Selecting software never changes the default worker or mounts its workspace in the selected pod."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    backend, apps, _ = _backend(runtime_paths=paths)
    image = "runner/tools@sha256:" + "a" * 64
    environment = WorkerEnvironment("tools", image, "Extra tools")
    named_key = named_worker_key(_TEST_SCOPED_WORKER_KEY_A, "a" * 32)
    with pytest.raises(WorkerBackendError, match="empty isolated scratch"):
        backend.ensure_worker(WorkerSpec(named_key, environment=environment))
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A))
    alternate = WorkerSpec(named_key, sandbox=WorkerSandboxConfig(), environment=environment)
    backend.ensure_worker(alternate)
    default, selected = [body["spec"]["template"]["spec"] for body in apps.created_bodies]
    assert default["containers"][0]["image"] == backend.config.image
    assert selected["containers"][0]["image"] == image
    mounts = selected["containers"][0]["volumeMounts"]
    assert not any("agents/" in mount.get("subPath", "") for mount in mounts)
    assert all(mount["readOnly"] for mount in mounts if ".shared_credentials" in mount.get("subPath", ""))
    backend.ensure_worker(alternate)
    assert len(apps.created_bodies) == 2


def test_idle_reconciliation_keeps_the_selected_isolated_worker_image(tmp_path: Path) -> None:
    """A template rebuild at zero replicas must render the same isolated image that drift detection saw."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    backend, apps, _ = _backend(runtime_paths=paths, reconcile_pod_templates=True)
    image = "runner/tools@sha256:" + "a" * 64
    key = named_worker_key(_TEST_SCOPED_WORKER_KEY_A, "a" * 32)
    spec = WorkerSpec(key, sandbox=WorkerSandboxConfig(), environment=WorkerEnvironment("tools", image, "Extra tools"))
    handle = backend.ensure_worker(spec, now=10.0)
    deployment = apps.deployments[handle.worker_id]
    deployment.spec.replicas = 0
    deployment.metadata.annotations["mindroom.ai/worker-status"] = "idle"
    deployment.metadata.annotations[ANNOTATION_TEMPLATE_HASH] = "stale-hash"

    idle = backend._handle_from_deployment(deployment, now=20.0)
    assert backend._reconcile_worker_deployment(idle, now=20.0) is not None
    rebuilt = apps.created_bodies[-1]
    assert rebuilt["spec"]["replicas"] == 0
    assert rebuilt["spec"]["template"]["spec"]["containers"][0]["image"] == image
    assert rebuilt["metadata"]["annotations"][ANNOTATION_WORKER_IMAGE] == image


def test_kubernetes_worker_pod_uses_image_pull_secrets_only_when_configured(tmp_path: Path) -> None:
    """Configured pull secrets recreate workers with them; unset secrets leave the pod template unchanged."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    assert "imagePullSecrets" not in apps_api.created_bodies[0]["spec"]["template"]["spec"]

    updated_backend, _, _ = _backend(runtime_paths=runtime_paths, image_pull_secrets=("private-registry-pull",))
    _wire_fake_apis(updated_backend, apps_api, core_api)
    updated_backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert apps_api.deleted_names == [handle.worker_id]
    assert apps_api.created_bodies[-1]["spec"]["template"]["spec"]["imagePullSecrets"] == [
        {"name": "private-registry-pull"},
    ]


def test_kubernetes_worker_never_receives_credentials_encryption_key(tmp_path: Path) -> None:
    """Workers get no copy of the primary's credential encryption key in their env, Secret, or startup manifest."""
    encryption_key = base64.urlsafe_b64encode(b"0" * 32).decode("ascii")
    extra_env_key = base64.urlsafe_b64encode(b"1" * 32).decode("ascii")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
        process_env={
            CREDENTIALS_ENCRYPTION_KEY_ENV: encryption_key,
            "MINDROOM_KUBERNETES_WORKER_ENV_JSON": json.dumps({CREDENTIALS_ENCRYPTION_KEY_ENV: extra_env_key}),
        },
    )
    backend, apps_api, core_api = _backend(
        runtime_paths=runtime_paths,
        extra_env={CREDENTIALS_ENCRYPTION_KEY_ENV: extra_env_key},
    )
    worker_key = _TEST_SCOPED_WORKER_KEY_A

    backend.ensure_worker(_spec(worker_key), now=10.0)

    deployment = apps_api.created_bodies[0]
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    startup_manifest = _load_startup_manifest(backend, worker_key=worker_key)
    worker_objects = json.dumps([deployment, core_api.created_secret_bodies, startup_manifest])
    assert CREDENTIALS_ENCRYPTION_KEY_ENV not in {env["name"] for env in container["env"]}
    assert CREDENTIALS_ENCRYPTION_KEY_ENV not in core_api.created_secret_bodies[0]["stringData"]
    assert encryption_key not in worker_objects
    assert extra_env_key not in worker_objects
    assert hashlib.sha256(encryption_key.encode("utf-8")).hexdigest() not in worker_objects


def test_kubernetes_backend_config_signature_changes_with_credentials_encryption_key(tmp_path: Path) -> None:
    """Credential encryption key changes should invalidate cached Kubernetes managers without storing the key."""
    base_env = {
        "MINDROOM_KUBERNETES_WORKER_IMAGE": "test-image",
        "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME": "test-pvc",
    }
    first_key = base64.urlsafe_b64encode(b"1" * 32).decode("ascii")
    second_key = base64.urlsafe_b64encode(b"2" * 32).decode("ascii")
    first_runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
        process_env={**base_env, CREDENTIALS_ENCRYPTION_KEY_ENV: first_key},
    )
    second_runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
        process_env={**base_env, CREDENTIALS_ENCRYPTION_KEY_ENV: second_key},
    )
    disabled_runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
        process_env=base_env,
    )

    first_signature = configure_kubernetes_worker_backend(
        first_runtime_paths,
        auth_token=_TEST_AUTH_TOKEN,
        storage_root=first_runtime_paths.storage_root,
    ).signature
    second_signature = configure_kubernetes_worker_backend(
        second_runtime_paths,
        auth_token=_TEST_AUTH_TOKEN,
        storage_root=second_runtime_paths.storage_root,
    ).signature
    disabled_signature = configure_kubernetes_worker_backend(
        disabled_runtime_paths,
        auth_token=_TEST_AUTH_TOKEN,
        storage_root=disabled_runtime_paths.storage_root,
    ).signature

    first_key_hash = hashlib.sha256(first_key.encode("utf-8")).hexdigest()
    assert first_signature != second_signature
    assert first_signature != disabled_signature
    assert first_key_hash in first_signature
    assert first_key not in "\n".join(first_signature)
    assert second_key not in "\n".join(second_signature)


def test_kubernetes_backend_can_use_one_precreated_auth_secret(tmp_path: Path) -> None:
    """Shared-namespace charts should need RBAC only for one tenant-owned Secret."""
    encryption_key = base64.urlsafe_b64encode(b"0" * 32).decode("ascii")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
        process_env={CREDENTIALS_ENCRYPTION_KEY_ENV: encryption_key},
    )
    auth_secret_name = "mindroom-worker-auth-demo"  # noqa: S105
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths, auth_secret_name=auth_secret_name)
    worker_key = _TEST_SCOPED_WORKER_KEY_A

    handle = backend.ensure_worker(_spec(worker_key), now=10.0)

    deployment = apps_api.created_bodies[0]
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    env_by_name = {env["name"]: env for env in container["env"]}
    assert env_by_name["MINDROOM_SANDBOX_PROXY_TOKEN"] == {
        "name": "MINDROOM_SANDBOX_PROXY_TOKEN",
        "valueFrom": {
            "secretKeyRef": {
                "name": auth_secret_name,
                "key": handle.worker_id,
            },
        },
    }
    assert CREDENTIALS_ENCRYPTION_KEY_ENV not in env_by_name
    assert encryption_key not in json.dumps(deployment)
    assert core_api.created_secret_bodies == []
    expected_secret_data = _encoded_secret_data({handle.worker_id: handle.auth_token})
    assert core_api.patched_secret_bodies[0] == (
        auth_secret_name,
        {"data": {**expected_secret_data, f"{handle.worker_id}.credentials-encryption-key": None}},
    )
    assert core_api.secrets[auth_secret_name].data == expected_secret_data


_INSTALLED_CLIENT_HOST = "https://kubernetes.invalid"


@contextmanager
def _installed_kubernetes_client(
    backend: _KubernetesWorkerBackend,
    objects: dict[str, dict[str, object]] | None = None,
) -> Iterator[SimpleNamespace]:
    """Point ``backend`` at the installed client, answered at urllib3 by a tiny API server over ``objects``.

    ``objects`` maps API paths to object JSON. The yielded ``sent`` records every request with its decoded body.
    """
    import urllib3  # noqa: PLC0415
    from kubernetes import client as kubernetes_client  # noqa: PLC0415
    from kubernetes.client.exceptions import ApiException  # noqa: PLC0415

    server = SimpleNamespace(objects=dict(objects or {}), sent=[])

    def answer(method: str, url: str, **kwargs: object) -> urllib3.HTTPResponse:
        path, _, query = url.removeprefix(_INSTALLED_CLIENT_HOST).partition("?")
        body = json.loads(cast("str", kwargs["body"])) if kwargs.get("body") else None
        content_type = cast("dict[str, str]", kwargs["headers"]).get("Content-Type")
        server.sent.append(SimpleNamespace(method=method, path=path, query=query, content_type=content_type, body=body))
        store = server.objects
        status, payload = 200, body
        if method == "GET" and "labelSelector" in query:
            payload = {"metadata": {}, "items": [item for key, item in store.items() if key.rpartition("/")[0] == path]}
        elif method == "POST":
            status, stored = 201, deepcopy(body)
            if stored["kind"] == "Deployment":
                stored["status"] = {"readyReplicas": stored["spec"]["replicas"], "observedGeneration": 1}
            store[f"{path}/{stored['metadata']['name']}"] = stored
        elif path not in store:
            status, payload = 404, {"kind": "Status", "code": 404}
        elif method in {"GET", "PATCH"}:
            payload = store[path]
        else:
            payload = store.pop(path)
        return urllib3.HTTPResponse(
            body=json.dumps(payload).encode(),
            status=status,
            headers={"Content-Type": "application/json"},
            preload_content=False,
        )

    api_client = kubernetes_client.ApiClient(kubernetes_client.Configuration(host=_INSTALLED_CLIENT_HOST))
    backend._resources.apps_api = kubernetes_client.AppsV1Api(api_client)
    backend._resources.core_api = kubernetes_client.CoreV1Api(api_client)
    backend._resources.api_exception_cls = ApiException
    with patch.object(api_client.rest_client.pool_manager, "request", side_effect=answer):
        yield server


def _writes(sent: list[SimpleNamespace]) -> list[tuple[str, str, str | None]]:
    return [(request.method, request.path, request.content_type) for request in sent if request.method != "GET"]


_NUMERIC_QUANTITY_EXTRA_CONTAINERS = [
    {
        "name": "trigger-listener",
        "image": "busybox",
        "env": [
            {"name": "CPU_LIMIT", "valueFrom": {"resourceFieldRef": {"resource": "limits.cpu", "divisor": 1}}},
            {"name": "MODE", "value": "listen"},
        ],
        "volumeMounts": [{"name": "trigger-state", "mountPath": "/state"}],
        "resources": {"requests": {"cpu": 0.5, "memory": "64Mi"}, "limits": {"cpu": 1}},
        "securityContext": {"runAsUser": 1000, "allowPrivilegeEscalation": False},
    },
]
_NUMERIC_QUANTITY_EXTRA_VOLUMES = [
    {"name": "trigger-state", "emptyDir": {"sizeLimit": 1024}},
    {"name": "trigger-config", "configMap": {"name": "trigger-config", "defaultMode": 0o444}},
    {
        "name": "pod-info",
        "projected": {
            "sources": [
                {
                    "downwardAPI": {
                        "items": [
                            {
                                "path": "cpu",
                                "resourceFieldRef": {
                                    "containerName": "trigger-listener",
                                    "resource": "limits.cpu",
                                    "divisor": 1,
                                },
                            },
                        ],
                    },
                },
            ],
        },
    },
]


def _sidecars_from_config(
    extra_containers: list[dict[str, object]],
    extra_volumes: list[dict[str, object]],
) -> dict[str, tuple[dict[str, object], ...]]:
    """Read extra containers and volumes the way the backend reads them from its config JSON."""
    env = {
        "MINDROOM_KUBERNETES_WORKER_EXTRA_CONTAINERS_JSON": json.dumps(extra_containers),
        "MINDROOM_KUBERNETES_WORKER_EXTRA_VOLUMES_JSON": json.dumps(extra_volumes),
    }
    return {
        "extra_containers": kubernetes_config_module._read_extra_containers_env(env),
        "extra_volumes": kubernetes_config_module._read_extra_volumes_env(env),
    }


_ALICE_USER_WORKER_KEY = "v1:tenant-123:user:~@alice:example.org"
_DEPLOYMENTS_PATH = "/apis/apps/v1/namespaces/chat/deployments"
_SERVICES_PATH = "/api/v1/namespaces/chat/services"
_SECRETS_PATH = "/api/v1/namespaces/chat/secrets"


def _full_featured_backend(
    monkeypatch: pytest.MonkeyPatch,
    **sidecars: tuple[dict[str, object], ...],
) -> tuple[_KubernetesWorkerBackend, dict[str, dict[str, object]]]:
    """Return a backend using every optional manifest feature, with the cluster objects it reads."""
    backend, _apps_api, _core_api = _backend(
        owner_deployment_name="mindroom-demo",
        colocate_with_control_plane_node=True,
        seccomp_profile={"type": "Localhost", "localhostProfile": "profiles/worker.json"},
        runtime_class_name="gvisor",
        image_pull_secrets=("registry-credentials",),
        tmp_size_limit="2Gi",
        user_resources={"@alice:example.org": {"requests": {"memory": "1Gi"}, "limits": {"memory": "4Gi"}}},
        extra_env={"EXAMPLE_FLAG": "1"},
        extra_annotations={"example.org/team": "research"},
        **(sidecars or _sidecars_from_config(_NUMERIC_QUANTITY_EXTRA_CONTAINERS, _NUMERIC_QUANTITY_EXTRA_VOLUMES)),
    )
    monkeypatch.setenv("HOSTNAME", "mindroom-control-plane")
    objects = {
        f"{_DEPLOYMENTS_PATH}/mindroom-demo": {
            "metadata": {"name": "mindroom-demo", "uid": "mindroom-demo-uid"},
            "spec": {"replicas": 1, "selector": {}, "template": {}},
        },
        "/api/v1/namespaces/chat/pods/mindroom-control-plane": {
            "metadata": {"name": "mindroom-control-plane"},
            "spec": {"nodeName": "node-a", "containers": []},
        },
    }
    return backend, objects


def test_kubernetes_worker_creates_go_through_the_installed_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """The installed client must accept and send unchanged every manifest a full-featured worker start creates."""
    backend, objects = _full_featured_backend(monkeypatch)
    validate = kubernetes_resources_module._validate_manifest
    with (
        _installed_kubernetes_client(backend, objects) as server,
        patch.object(kubernetes_resources_module, "_validate_manifest", wraps=validate) as validated,
    ):
        handle = backend.ensure_worker(_spec(_ALICE_USER_WORKER_KEY), now=10.0)

    worker_id = handle.worker_id
    # The client sends creates without a Content-Type, which the API server reads as JSON.
    assert _writes(server.sent) == [
        ("POST", _SECRETS_PATH, None),
        ("POST", _DEPLOYMENTS_PATH, None),
        ("POST", _SERVICES_PATH, None),
        ("PATCH", f"{_DEPLOYMENTS_PATH}/{worker_id}", "application/strategic-merge-patch+json"),
    ]
    created = {request.path: request.body for request in server.sent if request.method == "POST"}
    assert list(created.values()) == [call.args[0] for call in validated.call_args_list]
    deployment = created[_DEPLOYMENTS_PATH]
    # The fixture reaches the owner and control-plane pod reads, user resources, and numeric sidecar quantities.
    assert {body["metadata"]["ownerReferences"][0]["uid"] for body in created.values()} == {"mindroom-demo-uid"}
    pod_spec = deployment["spec"]["template"]["spec"]
    assert pod_spec["nodeName"] == "node-a"
    assert pod_spec["containers"][0]["resources"]["limits"]["memory"] == "4Gi"
    assert pod_spec["containers"][1]["resources"] == {
        "requests": {"cpu": "0.5", "memory": "64Mi"},
        "limits": {"cpu": "1"},
    }


def test_kubernetes_worker_patches_and_deletes_go_through_the_installed_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every patch and delete of a worker's objects must reach the API server with its content type and body."""
    # An explicit null must reach the patch: omitting it would keep a valueFrom the live object gained since.
    containers = deepcopy(_NUMERIC_QUANTITY_EXTRA_CONTAINERS)
    containers[0]["env"].append({"name": "CLEARED", "value": "set", "valueFrom": None})
    backend, objects = _full_featured_backend(
        monkeypatch,
        **_sidecars_from_config(containers, _NUMERIC_QUANTITY_EXTRA_VOLUMES),
    )
    resources = backend._resources
    with _installed_kubernetes_client(backend, objects) as server:
        handle = backend.ensure_worker(_spec(_ALICE_USER_WORKER_KEY), now=10.0)
        worker_id = handle.worker_id
        deployment_path = f"{_DEPLOYMENTS_PATH}/{worker_id}"
        running_annotations = server.objects[deployment_path]["metadata"]["annotations"]
        server.sent.clear()
        resources.apply_service(worker_id, ssh=False)
        resources.apply_auth_secret(worker_key=_ALICE_USER_WORKER_KEY, worker_id=worker_id)
        deployment_args = {
            "worker_key": _ALICE_USER_WORKER_KEY,
            "worker_id": worker_id,
            "state_subpath": handle.debug_metadata["state_subpath"],
            "annotations": {},
            "replicas": 1,
            "launch": _launch_of(backend),
        }
        resources.apply_deployment(**deployment_args)
        resources.patch_deployment(worker_id, replicas=0, annotations={"example.org/stopped": "yes"})
        assert resources.patch_deployment_annotations(worker_id, annotations={"example.org/used": "now"})
        resources.delete_service(worker_id)
        resources.delete_secret(worker_id)
        resources.delete_deployment(worker_id, timeout_seconds=1.0)
        assert not resources.patch_deployment_annotations(worker_id, annotations={"example.org/used": "later"})

    strategic = "application/strategic-merge-patch+json"
    assert _writes(server.sent) == [
        ("PATCH", f"{_SERVICES_PATH}/{worker_id}", _MERGE_PATCH),
        ("PATCH", f"{_SECRETS_PATH}/{worker_id}", "application/merge-patch+json"),
        ("PATCH", deployment_path, strategic),
        ("PATCH", deployment_path, strategic),
        ("PATCH", deployment_path, strategic),
        ("DELETE", f"{_SERVICES_PATH}/{worker_id}", None),
        ("DELETE", f"{_SECRETS_PATH}/{worker_id}", None),
        ("DELETE", deployment_path, None),
        ("PATCH", deployment_path, strategic),
    ]
    bodies = [request.body for request in server.sent if request.method != "GET"]
    assert bodies == [
        resources._service_manifest(worker_id, ssh=False),
        resources._auth_secret_patch(worker_key=_ALICE_USER_WORKER_KEY, worker_id=worker_id),
        resources._deployment_manifest(**deployment_args),
        {"metadata": {"annotations": {**running_annotations, "example.org/stopped": "yes"}}, "spec": {"replicas": 0}},
        {"metadata": {"annotations": {"example.org/used": "now"}}},
        None,
        None,
        None,
        {"metadata": {"annotations": {"example.org/used": "later"}}},
    ]
    assert "propagationPolicy=Foreground" in server.sent[-3].query
    assert bodies[2]["spec"]["template"]["spec"]["containers"][1]["env"][-1]["valueFrom"] is None


def test_kubernetes_worker_manifest_the_client_rejects_keeps_the_running_deployment() -> None:
    """A replacement the client's models reject fails before the delete, naming the field but not its value."""
    sidecar = {
        "name": "trigger-listener",
        "image": "busybox",
        "env": [{"name": "TOKEN", "hunter2-key": "hunter2-value"}],
    }
    backend, _apps_api, _core_api = _backend(extra_containers=(sidecar,))
    running = {"metadata": {"name": "mindroom-worker-a"}, "spec": {"replicas": 1, "selector": {}, "template": {}}}
    with (
        _installed_kubernetes_client(backend, {f"{_DEPLOYMENTS_PATH}/mindroom-worker-a": running}) as server,
        pytest.raises(WorkerBackendError) as raised,
    ):
        backend._resources.apply_deployment(
            worker_key=_TEST_SCOPED_WORKER_KEY_A,
            worker_id="mindroom-worker-a",
            state_subpath="workers/a",
            annotations={},
            replicas=1,
            launch=_launch_of(backend),
            recreate=True,
        )

    assert [request.method for request in server.sent] == ["GET"]
    assert "spec.template.spec.containers.1.env.0: invalid value (extra_forbidden)" in str(raised.value)
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None
    assert "hunter2" not in str(raised.value)


def test_kubernetes_auth_secret_the_client_rejects_fails_before_any_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Secret manifest is checked before its read, so no API error from that read is chained into the failure."""
    backend, _apps_api, _core_api = _backend()
    resources = backend._resources
    manifest = resources._auth_secret_manifest(worker_key=_TEST_SCOPED_WORKER_KEY_A, worker_id="mindroom-worker-a")
    monkeypatch.setattr(resources, "_auth_secret_manifest", lambda **_kwargs: {**manifest, "stringdata": {}})
    with (
        _installed_kubernetes_client(backend) as server,
        pytest.raises(WorkerBackendError, match=r"top level: invalid value \(extra_forbidden\)") as raised,
    ):
        resources.apply_auth_secret(worker_key=_TEST_SCOPED_WORKER_KEY_A, worker_id="mindroom-worker-a")

    assert server.sent == []
    assert raised.value.__context__ is None


def test_kubernetes_deployment_read_before_its_status_is_not_ready() -> None:
    """A typed Deployment read before the controller writes status is unready, not an error."""
    from kubernetes import client as kubernetes_client  # noqa: PLC0415

    backend, _apps_api, _core_api = _backend()
    spec = {"replicas": 1, "selector": {}, "template": {}}
    deployment = kubernetes_client.V1Deployment.from_dict({"metadata": {"name": "mindroom-worker-a"}, "spec": spec})

    assert deployment.status is None
    assert not backend._deployment_ready(deployment)


def test_kubernetes_state_root_retirement_goes_through_the_installed_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retiring an older release's worker lists raw Deployments and Pods and scales it down with a strategic patch."""
    monkeypatch.setattr(legacy_state_root_mounts, "_warn_to_check_for_links", lambda *_args: None)
    backend, _apps_api, _core_api = _backend()
    old_worker = {
        "metadata": {"name": "mindroom-worker-old", "labels": {"mindroom.ai/worker-id": "mindroom-worker-old"}},
        "spec": {"replicas": 1, "selector": {}, "template": {}},
    }
    with _installed_kubernetes_client(backend, {f"{_DEPLOYMENTS_PATH}/mindroom-worker-old": old_worker}) as server:
        legacy_state_root_mounts.retire_kubernetes_state_root_worker_mounts(backend._resources)

    assert [(request.method, request.path) for request in server.sent] == [
        ("GET", _DEPLOYMENTS_PATH),
        ("PATCH", f"{_DEPLOYMENTS_PATH}/mindroom-worker-old"),
        ("GET", "/api/v1/namespaces/chat/pods"),
    ]
    scale_down = server.sent[1]
    assert scale_down.content_type == "application/strategic-merge-patch+json"
    assert scale_down.body["spec"] == {"replicas": 0}
    assert scale_down.body["metadata"]["annotations"]["mindroom.ai/worker-status"] == "idle"


def test_kubernetes_raw_lists_through_the_installed_client_release_their_connections() -> None:
    """The unparsed list calls read ``.data`` and release the connection of the installed client's raw response."""
    import urllib3  # noqa: PLC0415

    backend, _apps_api, _core_api = _backend()
    worker = {
        "metadata": {"name": "mindroom-worker-a", "labels": {}, "generation": 2},
        "spec": {"replicas": 1},
        "status": {"readyReplicas": 1, "observedGeneration": 2},
    }
    with (
        _installed_kubernetes_client(backend, {f"{_DEPLOYMENTS_PATH}/mindroom-worker-a": worker}),
        patch.object(urllib3.HTTPResponse, "release_conn", autospec=True) as release_conn,
    ):
        deployments = backend._resources.list_deployments()
        assert release_conn.call_count == 1
        with pytest.raises(WorkerBackendError, match="Remove all Kubernetes worker Deployments"):
            backend._resources.check_workers_absent_for_storage_upgrade(timeout_seconds=5.0)

    assert [deployment.metadata.name for deployment in deployments] == ["mindroom-worker-a"]
    assert deployments[0].status.ready_replicas == 1
    assert release_conn.call_count == 2


def test_kubernetes_auth_secret_patch_goes_through_the_installed_client() -> None:
    """The shared Secret patch must be a merge patch whose nulls delete keys, never a strategic merge patch."""
    backend, _apps_api, _core_api = _backend(auth_secret_name="auth")  # noqa: S106
    with _installed_kubernetes_client(backend, {f"{_SECRETS_PATH}/auth": {"metadata": {"name": "auth"}}}) as server:
        backend._resources.delete_secret("worker-a")

    assert _writes(server.sent) == [("PATCH", f"{_SECRETS_PATH}/auth", "application/merge-patch+json")]
    assert server.sent[0].body == {"data": {"worker-a": None, "worker-a.credentials-encryption-key": None}}


def test_kubernetes_backend_cleanup_removes_only_own_key_from_tenant_auth_secret(tmp_path: Path) -> None:
    """Cleaning up one idle worker should null out only its key in the shared tenant Secret."""
    encryption_key = base64.urlsafe_b64encode(b"0" * 32).decode("ascii")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
        process_env={CREDENTIALS_ENCRYPTION_KEY_ENV: encryption_key},
    )
    auth_secret_name = "mindroom-worker-auth-demo"  # noqa: S105
    backend, _apps_api, core_api = _backend(runtime_paths=runtime_paths, auth_secret_name=auth_secret_name)
    other_worker_id = "mindroom-worker-other"
    core_api.secrets[auth_secret_name].data = {other_worker_id: "preexisting"}
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    backend.cleanup_idle_workers(now=80.0)

    assert core_api.deleted_secret_names == []
    delete_patch = (
        auth_secret_name,
        {"data": {handle.worker_id: None, f"{handle.worker_id}.credentials-encryption-key": None}},
    )
    assert delete_patch in core_api.patched_secret_bodies
    tenant_secret = core_api.secrets[auth_secret_name]
    assert handle.worker_id not in tenant_secret.data
    assert f"{handle.worker_id}.credentials-encryption-key" not in tenant_secret.data
    assert tenant_secret.data[other_worker_id] == "preexisting"


def test_kubernetes_backend_retires_only_one_exact_run_worker_idempotently(tmp_path: Path) -> None:
    """Script retirement removes one run worker while preserving its canonical worker."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    base_key = "v1:test:user_agent:@alice:example.test:watcher"
    run_key = script_worker_key_for_run(base_key, f"script-{'c' * 32}")
    ordinary = backend.ensure_worker(_spec(base_key, private_agent_names=frozenset()), now=1.0)
    retired = backend.ensure_worker(_spec(run_key, private_agent_names=frozenset()), now=1.0)
    ordinary_root = backend.storage_root / backend._state_subpath(base_key)
    retired_root = backend.storage_root / backend._state_subpath(run_key)

    backend.retire_worker(run_key)
    backend.retire_worker(run_key)

    assert retired.worker_id not in apps_api.deployments
    assert retired.worker_id not in core_api.services
    assert retired.worker_id not in core_api.secrets
    assert retired_root.exists() is False
    assert apps_api.deleted_propagation_policies[-2:] == ["Foreground", "Foreground"]
    assert ordinary.worker_id in apps_api.deployments
    assert ordinary.worker_id in core_api.services
    assert ordinary.worker_id in core_api.secrets
    assert ordinary_root.is_dir()
    assert [handle.worker_key for handle in backend.list_workers()] == [base_key]


@pytest.mark.parametrize("deleted_elsewhere", [False, True])
def test_kubernetes_retirement_waits_for_the_deployment_to_be_gone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deleted_elsewhere: bool,
) -> None:
    """Retirement returns once the Deployment is gone, also when another actor deleted it first."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    run_key = script_worker_key_for_run("v1:test:user_agent:@alice:example.test:watcher", f"script-{'d' * 32}")
    retired = backend.ensure_worker(_spec(run_key, private_agent_names=frozenset()), now=1.0)
    if deleted_elsewhere:

        def delete_already_gone(name: str, *_args: object, **_kwargs: object) -> None:
            apps_api.deployments.pop(name, None)
            raise _FakeApiError(404)

        monkeypatch.setattr(apps_api, "delete_namespaced_deployment", delete_already_gone)
    else:
        apps_api.delete_read_lag_by_name[retired.worker_id] = 1

    backend.retire_worker(run_key)

    assert retired.worker_id not in apps_api.deployments
    assert (backend.storage_root / backend._state_subpath(run_key)).exists() is False


def test_kubernetes_backend_refuses_retirement_when_deployment_key_mismatches(tmp_path: Path) -> None:
    """A colliding Deployment name cannot authorize deletion for another worker key."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    run_key = script_worker_key_for_run(
        "v1:test:user_agent:@alice:example.test:watcher",
        f"script-{'d' * 32}",
    )
    handle = backend.ensure_worker(_spec(run_key, private_agent_names=frozenset()), now=1.0)
    apps_api.deployments[handle.worker_id].metadata.annotations[ANNOTATION_WORKER_KEY] = "another-worker"
    state_root = backend.storage_root / backend._state_subpath(run_key)

    with pytest.raises(WorkerBackendError, match="does not match retirement key"):
        backend.retire_worker(run_key)

    assert handle.worker_id in apps_api.deployments
    assert handle.worker_id in core_api.services
    assert handle.worker_id in core_api.secrets
    assert state_root.is_dir()


def test_kubernetes_backend_refuses_retirement_without_exact_state_identity(tmp_path: Path) -> None:
    """Run state must identify its exact worker key before recursive deletion."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    run_key = script_worker_key_for_run(
        "v1:test:user_agent:@alice:example.test:watcher",
        f"script-{'e' * 32}",
    )
    handle = backend.ensure_worker(_spec(run_key, private_agent_names=frozenset()), now=1.0)
    state_root = backend.storage_root / backend._state_subpath(run_key)
    sandbox_startup_manifest_path(state_root).write_text("{}", encoding="utf-8")

    with pytest.raises(WorkerBackendError, match="exact worker key"):
        backend.retire_worker(run_key)

    assert handle.worker_id in apps_api.deployments
    assert handle.worker_id in core_api.services
    assert handle.worker_id in core_api.secrets
    assert state_root.is_dir()


def test_kubernetes_backend_reapply_removes_worker_secret_key(tmp_path: Path) -> None:
    """Reapplying a worker Secret removes the encryption key an earlier release stored there."""
    encryption_key = base64.urlsafe_b64encode(b"0" * 32).decode("ascii")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
        process_env={CREDENTIALS_ENCRYPTION_KEY_ENV: encryption_key},
    )
    backend, _apps_api, core_api = _backend(runtime_paths=runtime_paths)
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    core_api.secrets[handle.worker_id].data |= _encoded_secret_data({CREDENTIALS_ENCRYPTION_KEY_ENV: encryption_key})
    backend._invalidate_ready_worker(_TEST_SCOPED_WORKER_KEY_A)

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=20.0)

    assert core_api.secrets[handle.worker_id].data == _encoded_secret_data(
        {"MINDROOM_SANDBOX_PROXY_TOKEN": handle.auth_token},
    )


def test_kubernetes_backend_reapply_removes_shared_secret_key(tmp_path: Path) -> None:
    """Reapplying a shared Secret entry removes the worker encryption key an earlier release stored there."""
    encryption_key = base64.urlsafe_b64encode(b"0" * 32).decode("ascii")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
        process_env={CREDENTIALS_ENCRYPTION_KEY_ENV: encryption_key},
    )
    auth_secret_name = "mindroom-worker-auth-demo"  # noqa: S105
    backend, _apps_api, core_api = _backend(runtime_paths=runtime_paths, auth_secret_name=auth_secret_name)
    worker_id = backend._worker_id(_TEST_SCOPED_WORKER_KEY_A)
    encryption_secret_key = f"{worker_id}.credentials-encryption-key"
    core_api.secrets[auth_secret_name].data = _encoded_secret_data({encryption_secret_key: encryption_key})

    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert core_api.secrets[auth_secret_name].data == _encoded_secret_data({worker_id: handle.auth_token})


def test_kubernetes_backend_startup_failure_removes_key_from_tenant_auth_secret(tmp_path: Path) -> None:
    """Failing to apply the worker Deployment should release the tenant-Secret key."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    auth_secret_name = "mindroom-worker-auth-demo"  # noqa: S105
    backend, _apps_api, core_api = _backend(runtime_paths=runtime_paths, auth_secret_name=auth_secret_name)

    def apply_deployment_with_failure(**_kwargs: object) -> object:
        msg = "deployment apply failed"
        raise WorkerBackendError(msg)

    backend._resources.apply_deployment = apply_deployment_with_failure  # type: ignore[method-assign]
    worker_id = backend._worker_id(_TEST_SCOPED_WORKER_KEY_A)

    with pytest.raises(WorkerBackendError):
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    delete_patch = (
        auth_secret_name,
        {"data": {worker_id: None, f"{worker_id}.credentials-encryption-key": None}},
    )
    assert delete_patch in core_api.patched_secret_bodies
    assert worker_id not in core_api.secrets[auth_secret_name].data


def test_kubernetes_backend_recreate_failure_removes_orphaned_tenant_auth_secret_key(tmp_path: Path) -> None:
    """If recreate deletes the worker Deployment before failing, the shared Secret key must be released."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    auth_secret_name = "mindroom-worker-auth-demo"  # noqa: S105
    backend, apps_api, core_api = _backend(
        runtime_paths=runtime_paths,
        auth_secret_name=auth_secret_name,
        idle_timeout_seconds=600.0,
    )
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    deployment = apps_api.deployments[handle.worker_id]
    deployment.metadata.annotations[ANNOTATION_TEMPLATE_HASH] = "stale"

    def recreate_with_failure(deployment_name: str, _manifest: dict[str, object], *, timeout_seconds: float) -> None:
        _ = timeout_seconds
        apps_api.delete_namespaced_deployment(deployment_name, backend.config.namespace)
        msg = "deployment recreate failed"
        raise WorkerBackendError(msg)

    backend._resources._recreate_deployment = recreate_with_failure  # type: ignore[method-assign]

    with pytest.raises(WorkerBackendError, match="deployment recreate failed"):
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=310.0)

    assert handle.worker_id not in apps_api.deployments
    assert handle.worker_id not in core_api.secrets[auth_secret_name].stringData
    assert handle.worker_id not in core_api.secrets[auth_secret_name].data


def test_kubernetes_backend_shared_auth_secret_cleanup_ignores_missing_secret(tmp_path: Path) -> None:
    """Cleanup should stay idempotent if the shared tenant auth Secret was already removed."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    auth_secret_name = "mindroom-worker-auth-demo"  # noqa: S105
    backend, _apps_api, core_api = _backend(runtime_paths=runtime_paths, auth_secret_name=auth_secret_name)
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    core_api.secrets.pop(auth_secret_name)

    cleaned = backend.cleanup_idle_workers(now=80.0)

    assert [worker.worker_key for worker in cleaned] == [_TEST_SCOPED_WORKER_KEY_A]
    assert (
        auth_secret_name,
        {"data": {handle.worker_id: None, f"{handle.worker_id}.credentials-encryption-key": None}},
    ) in core_api.patched_secret_bodies


def test_kubernetes_backend_recreates_worker_when_startup_manifest_changes(tmp_path: Path) -> None:
    """Changing startup state should force a worker Deployment recreate."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    initial_snapshot = deepcopy(_TEST_TOOL_VALIDATION_SNAPSHOT)
    updated_snapshot = deepcopy(_TEST_TOOL_VALIDATION_SNAPSHOT)
    updated_snapshot["search"] = {
        "config_fields": ["engine"],
        "agent_override_fields": [],
        "authored_override_validator": "default",
        "runtime_loadable": True,
    }
    backend, apps_api, core_api = _backend(
        runtime_paths=runtime_paths,
        owner_deployment_name="mindroom-demo",
        tool_validation_snapshot=initial_snapshot,
    )
    worker_key = _TEST_SCOPED_WORKER_KEY_A

    handle = backend.ensure_worker(_spec(worker_key), now=10.0)

    initial_deployment = apps_api.created_bodies[0]
    initial_manifest_hash = initial_deployment["spec"]["template"]["metadata"]["annotations"][
        _ANNOTATION_STARTUP_MANIFEST_HASH
    ]

    updated_backend, _, _ = _backend(
        runtime_paths=runtime_paths,
        owner_deployment_name="mindroom-demo",
        tool_validation_snapshot=updated_snapshot,
    )
    updated_backend._resources.apps_api = apps_api
    updated_backend._resources.core_api = core_api
    updated_backend._resources.api_exception_cls = _FakeApiError

    updated_backend.ensure_worker(_spec(worker_key), now=20.0)

    assert apps_api.deleted_names == [handle.worker_id]
    assert len(apps_api.created_bodies) == 2
    updated_deployment = apps_api.created_bodies[1]
    updated_manifest_hash = updated_deployment["spec"]["template"]["metadata"]["annotations"][
        _ANNOTATION_STARTUP_MANIFEST_HASH
    ]
    assert updated_manifest_hash != initial_manifest_hash


def test_kubernetes_backend_commits_parent_runtime_env_into_worker_payload(tmp_path: Path) -> None:
    """Dedicated worker startup payloads should keep worker control env while denying ambient provider and arbitrary runtime env."""
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    credentials_path = tmp_path / "google-credentials.json"
    credentials_path.write_text('{"type":"service_account"}\n', encoding="utf-8")
    storage_mount_path = tmp_path / "worker-storage"
    storage_mount_path.mkdir()
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    (config_dir / ".env").write_text(
        (
            "MINDROOM_NAMESPACE=alpha1234\n"
            "MATRIX_HOMESERVER=http://dotenv-hs\n"
            "MATRIX_SERVER_NAME=alpha.example\n"
            "MATRIX_ACCESS_TOKEN=matrix-access-secret\n"
            "MATRIX_REGISTRATION_TOKEN=matrix-registration-secret\n"
            "CUSTOMER_ID=tenant-123\n"
            "ACCOUNT_ID=account-456\n"
            f"GOOGLE_APPLICATION_CREDENTIALS={credentials_path}\n"
            "GOOGLE_CLOUD_PROJECT=demo-project\n"
            "GOOGLE_CLOUD_LOCATION=us-central1\n"
            "OPENAI_BASE_URL=http://example.invalid/v1\n"
            "CUSTOM_API_TOKEN=custom-secret\n"
            "ANTHROPIC_API_KEY=sk-secret\n"
        ),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        process_env={
            "MINDROOM_SANDBOX_CREDENTIAL_POLICY_JSON": '{"shell":["github"]}',
            "MINDROOM_SANDBOX_PROXY_TOKEN": "test-token",
            "MINDROOM_SANDBOX_PROXY_TOOLS": "*",
            "MINDROOM_SANDBOX_PROXY_URL": "http://runner.example.invalid",
            "MINDROOM_SANDBOX_SHARED_STORAGE_ROOT": str(tmp_path / "primary-shared-root"),
            "MINDROOM_LOCAL_CLIENT_SECRET": "client-secret",
        },
    )
    backend, _apps_api, _core_api = _backend(
        runtime_paths=runtime_paths,
        storage_mount_path=str(storage_mount_path),
    )

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    committed_runtime = deserialize_runtime_paths(
        _load_startup_manifest(backend, worker_key=_TEST_SCOPED_WORKER_KEY_A)["runtime_paths"],
    )
    state_subpath = Path("workers") / worker_dir_name(_TEST_SCOPED_WORKER_KEY_A)
    local_credentials_path = runtime_paths.storage_root / state_subpath / ".runtime" / credentials_path.name

    assert committed_runtime.env_value("MINDROOM_NAMESPACE") == "alpha1234"
    assert committed_runtime.env_value("MATRIX_HOMESERVER") == "http://dotenv-hs"
    assert committed_runtime.env_value("MATRIX_SERVER_NAME") == "alpha.example"
    assert committed_runtime.env_value("MATRIX_ACCESS_TOKEN") is None
    assert committed_runtime.env_value("MATRIX_REGISTRATION_TOKEN") is None
    assert committed_runtime.env_value("CUSTOMER_ID") == "tenant-123"
    assert committed_runtime.env_value("ACCOUNT_ID") == "account-456"
    assert committed_runtime.env_value("GOOGLE_APPLICATION_CREDENTIALS") is None
    assert committed_runtime.env_value("GOOGLE_CLOUD_PROJECT") is None
    assert committed_runtime.env_value("GOOGLE_CLOUD_LOCATION") is None
    assert committed_runtime.env_value("OPENAI_BASE_URL") is None
    assert committed_runtime.env_value("CUSTOM_API_TOKEN") is None
    assert committed_runtime.env_value("ANTHROPIC_API_KEY") is None
    assert committed_runtime.env_value("MINDROOM_SANDBOX_CREDENTIAL_POLICY_JSON") is None
    assert committed_runtime.env_value("MINDROOM_SANDBOX_PROXY_TOKEN") is None
    assert committed_runtime.env_value("MINDROOM_SANDBOX_PROXY_TOOLS") is None
    assert committed_runtime.env_value("MINDROOM_SANDBOX_PROXY_URL") is None
    assert committed_runtime.env_value("MINDROOM_SANDBOX_SHARED_STORAGE_ROOT") is None
    assert committed_runtime.env_value("MINDROOM_LOCAL_CLIENT_SECRET") is None
    assert not local_credentials_path.exists()


def test_kubernetes_backend_uses_provided_validation_snapshot(tmp_path: Path) -> None:
    """Worker env should reflect the authoritative snapshot passed into the backend."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    custom_snapshot = {
        "worker_only": {
            "config_fields": [],
            "agent_override_fields": [],
            "authored_override_validator": "default",
            "runtime_loadable": False,
        },
    }
    backend, apps_api, _core_api = _backend(
        runtime_paths=runtime_paths,
        owner_deployment_name="mindroom-demo",
        tool_validation_snapshot=custom_snapshot,
    )

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    deployment = apps_api.created_bodies[0]
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    env_values = {env["name"]: env.get("value") for env in container["env"]}

    assert env_values["MINDROOM_SANDBOX_STARTUP_MANIFEST_PATH"] is not None
    assert (
        _load_startup_manifest(backend, worker_key=_TEST_SCOPED_WORKER_KEY_A)["tool_validation_snapshot"]
        == custom_snapshot
    )


def test_kubernetes_backend_drops_host_local_adc_path_when_not_mounted(tmp_path: Path) -> None:
    """Dedicated worker payloads must not serialize unusable host-local ADC paths."""
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        process_env={"GOOGLE_APPLICATION_CREDENTIALS": "/host/path/adc.json"},
    )
    backend, _apps_api, _core_api = _backend(
        runtime_paths=runtime_paths,
        storage_mount_path=str(tmp_path / "not-mounted-storage"),
    )

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    committed_runtime = deserialize_runtime_paths(
        _load_startup_manifest(backend, worker_key=_TEST_SCOPED_WORKER_KEY_A)["runtime_paths"],
    )

    assert committed_runtime.env_value("GOOGLE_APPLICATION_CREDENTIALS") is None


@pytest.mark.parametrize(
    "config_relative_path",
    ["content-bundles/team-config/agent-config.yaml", "team-config/content/environments/prod/agent-config.yaml"],
)
def test_kubernetes_worker_never_receives_the_primary_config(tmp_path: Path, config_relative_path: str) -> None:
    """Workers keep the primary's config path for resolving snapshot paths but mount nothing that holds its config."""
    config_path = tmp_path / "storage" / config_relative_path
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\n    api_key: sk-config-secret\n"
        "agents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    (config_path.parent / ".env").write_text("OPENAI_API_KEY=sk-env-secret\n", encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=tmp_path / "storage")
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths, storage_mount_path="/app/agent_data")

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    deployment = apps_api.created_bodies[0]
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    env_by_name = {env["name"]: env for env in container["env"]}
    worker_config_path = f"/app/agent_data/{config_relative_path}"
    config_top_level = f"/app/agent_data/{config_relative_path.split('/', maxsplit=1)[0]}"
    assert env_by_name["MINDROOM_CONFIG_PATH"]["value"] == str(config_path.resolve())
    assert not any(
        worker_config_path.startswith(mount["mountPath"]) or mount["mountPath"].startswith(config_top_level)
        for mount in container["volumeMounts"]
    )
    assert deployment["spec"]["template"]["spec"]["volumes"] == [
        {"name": "worker-storage", "persistentVolumeClaim": {"claimName": "mindroom-storage"}},
        {"name": "worker-tmp", "emptyDir": {"sizeLimit": "1Gi"}},
    ]
    committed_runtime = deserialize_runtime_paths(
        _load_startup_manifest(backend, worker_key=_TEST_SCOPED_WORKER_KEY_A)["runtime_paths"],
    )
    assert committed_runtime.config_path == config_path.resolve()
    assert "sk-config-secret" not in json.dumps(deployment)
    assert "sk-env-secret" not in json.dumps(_load_startup_manifest(backend, worker_key=_TEST_SCOPED_WORKER_KEY_A))


def test_kubernetes_backend_availability_uses_runtime_env_values(tmp_path: Path) -> None:
    """Kubernetes backend availability should honor the explicit runtime context."""
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    (config_dir / ".env").write_text(
        (
            "MINDROOM_WORKER_BACKEND=kubernetes\n"
            "MINDROOM_KUBERNETES_WORKER_IMAGE=test-image\n"
            "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME=test-pvc\n"
            "MINDROOM_SANDBOX_PROXY_TOKEN=test-token\n"
        ),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path)

    assert worker_backend_kind(runtime_paths) is WorkerBackendKind.KUBERNETES
    assert runtime_paths.env_value("MINDROOM_KUBERNETES_WORKER_IMAGE") == "test-image"
    assert configured_primary_worker_manager_identity(runtime_paths) is not None


@pytest.mark.parametrize(
    "name",
    ["MINDROOM_TAILNET_SSH_GATEWAY_TOKEN", "TAILNET_SSH_GATEWAY_TOKEN", "TAILNET_SSH_AUTH_KEY", "TS_AUTHKEY"],
)
def test_kubernetes_worker_config_rejects_tailnet_secrets_in_extra_env(tmp_path: Path, name: str) -> None:
    """The Kubernetes extra-env option cannot pass a tailnet secret to the worker pod."""
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MINDROOM_KUBERNETES_WORKER_IMAGE": "test-image",
            "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME": "test-pvc",
            "MINDROOM_KUBERNETES_WORKER_ENV_JSON": json.dumps({name: "test-only"}),
        },
    )

    with pytest.raises(WorkerBackendError, match=rf"reserved env vars: {name}") as error:
        KubernetesWorkerBackendConfig.from_runtime(paths)
    assert "test-only" not in str(error.value)


@pytest.mark.parametrize("prefix", ["agent_state", "agent_state/private_instances", "tracking", "../workers", "", "  "])
def test_kubernetes_worker_scratch_prefix_stays_out_of_reserved_trees(tmp_path: Path, prefix: str) -> None:
    """The backend and storage-format gate agree on invalid prefixes and empty overrides."""
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path,
        process_env={
            "MINDROOM_KUBERNETES_WORKER_IMAGE": "test-image",
            "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME": "test-pvc",
            "MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX": prefix,
        },
    )
    if prefix.strip():
        with pytest.raises(WorkerBackendError, match="MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX"):
            KubernetesWorkerBackendConfig.from_runtime(paths)
    else:
        assert KubernetesWorkerBackendConfig.from_runtime(paths).storage_subpath_prefix == "workers"


def test_kubernetes_backend_config_resource_envs_override_defaults(tmp_path: Path) -> None:
    """Resource request/limit env vars override the built-in defaults."""
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    (config_dir / ".env").write_text(
        (
            "MINDROOM_WORKER_BACKEND=kubernetes\n"
            "MINDROOM_KUBERNETES_WORKER_IMAGE=test-image\n"
            "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME=test-pvc\n"
            "MINDROOM_KUBERNETES_WORKER_MEMORY_REQUEST=2Gi\n"
            "MINDROOM_KUBERNETES_WORKER_MEMORY_LIMIT=8Gi\n"
            "MINDROOM_KUBERNETES_WORKER_CPU_REQUEST=500m\n"
            "MINDROOM_KUBERNETES_WORKER_CPU_LIMIT=2\n"
            "MINDROOM_KUBERNETES_WORKER_TMP_SIZE_LIMIT=8Gi\n"
        ),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path)

    config = KubernetesWorkerBackendConfig.from_runtime(runtime_paths)

    assert config.resource_requests == {"memory": "2Gi", "cpu": "500m"}
    assert config.resource_limits == {"memory": "8Gi", "cpu": "2"}
    assert config.tmp_size_limit == "8Gi"


def test_kubernetes_backend_config_resources_default_when_env_unset(tmp_path: Path) -> None:
    """Resource defaults kick in when no override env vars are present."""
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    (config_dir / ".env").write_text(
        (
            "MINDROOM_WORKER_BACKEND=kubernetes\n"
            "MINDROOM_KUBERNETES_WORKER_IMAGE=test-image\n"
            "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME=test-pvc\n"
        ),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path)

    config = KubernetesWorkerBackendConfig.from_runtime(runtime_paths)

    assert config.resource_requests == {"memory": "256Mi", "cpu": "100m"}
    assert config.resource_limits == {"memory": "1Gi", "cpu": "500m"}
    assert config.tmp_size_limit is None
    assert config.user_resources == {}
    assert config.enable_service_links is False


def test_kubernetes_backend_config_reads_all_three_script_resource_profiles(tmp_path: Path) -> None:
    """Runtime configuration carries exact administrator-owned quantities and the selected default."""
    profiles = {
        "small": {
            "requests": {"cpu": "50m", "memory": "128Mi"},
            "limits": {"cpu": "250m", "memory": "512Mi"},
        },
        "standard": {
            "requests": {"cpu": "200m", "memory": "512Mi"},
            "limits": {"cpu": "1", "memory": "2Gi"},
        },
        "large": {
            "requests": {"cpu": "750m", "memory": "2Gi"},
            "limits": {"cpu": "3", "memory": "10Gi"},
        },
    }
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    (config_dir / ".env").write_text(
        "\n".join(
            (
                "MINDROOM_WORKER_BACKEND=kubernetes",
                "MINDROOM_KUBERNETES_WORKER_IMAGE=test-image",
                "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME=test-pvc",
                "MINDROOM_KUBERNETES_DEFAULT_SCRIPT_RESOURCE_PROFILE=standard",
                f"MINDROOM_KUBERNETES_SCRIPT_RESOURCE_PROFILES_JSON={json.dumps(profiles)}",
            ),
        ),
        encoding="utf-8",
    )

    config = KubernetesWorkerBackendConfig.from_runtime(resolve_primary_runtime_paths(config_path=config_path))

    assert config.default_script_resource_profile == "standard"
    assert config.script_resource_profiles == profiles


_BOUNDED_PROFILE = {"requests": {"cpu": "100m", "memory": "256Mi"}, "limits": {"cpu": "500m", "memory": "1Gi"}}


@pytest.mark.parametrize(
    "profiles",
    [
        {"small": {}},
        dict.fromkeys(("small", "standard", "large", "huge"), _BOUNDED_PROFILE),
    ],
)
def test_kubernetes_backend_config_rejects_profiles_other_than_exactly_the_three(
    tmp_path: Path,
    profiles: dict[str, object],
) -> None:
    """Operators cannot expose a profile name without bounded quantities, or one scripts cannot request."""
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    (config_dir / ".env").write_text(
        "MINDROOM_WORKER_BACKEND=kubernetes\n"
        "MINDROOM_KUBERNETES_WORKER_IMAGE=test-image\n"
        "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME=test-pvc\n"
        f"MINDROOM_KUBERNETES_SCRIPT_RESOURCE_PROFILES_JSON={json.dumps(profiles)}",
        encoding="utf-8",
    )

    with pytest.raises(WorkerBackendError, match="exactly small, standard, and large"):
        KubernetesWorkerBackendConfig.from_runtime(resolve_primary_runtime_paths(config_path=config_path))


def test_kubernetes_backend_config_reads_user_resource_overrides(tmp_path: Path) -> None:
    """Per-user overrides may set any subset of cpu and memory requests and limits."""
    overrides = {
        "@alice:example.org": {"limits": {"memory": "4Gi"}},
        "@bob:example.org": {"requests": {"cpu": "1"}, "limits": {"cpu": "2", "memory": "8Gi"}},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_KUBERNETES_WORKER_IMAGE": "test-image",
            "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME": "test-pvc",
            "MINDROOM_KUBERNETES_WORKER_USER_RESOURCES_JSON": json.dumps(overrides),
        },
    )

    config = KubernetesWorkerBackendConfig.from_runtime(runtime_paths)

    assert config.user_resources == overrides


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("[]", "must contain a JSON object"),
        ('{"alice": {"limits": {"memory": "4Gi"}}}', "keys must be Matrix user IDs"),
        ('{"@alice:example.org": {"limit": {"memory": "4Gi"}}}', "must define requests, limits, or both"),
        ('{"@alice:example.org": {}}', "must define requests, limits, or both"),
        ('{"@alice:example.org": {"limits": {"ephemeral-storage": "4Gi"}}}', "non-empty cpu or memory"),
        ('{"@alice:example.org": {"limits": {"memory": 4}}}', "non-empty cpu or memory"),
    ],
)
def test_kubernetes_backend_config_rejects_invalid_user_resource_overrides(
    tmp_path: Path,
    raw: str,
    message: str,
) -> None:
    """Overrides stay as strict as the script resource profiles."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_KUBERNETES_WORKER_IMAGE": "test-image",
            "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME": "test-pvc",
            "MINDROOM_KUBERNETES_WORKER_USER_RESOURCES_JSON": raw,
        },
    )

    with pytest.raises(WorkerBackendError, match=message):
        KubernetesWorkerBackendConfig.from_runtime(runtime_paths)


def test_kubernetes_backend_config_allows_service_links_override(tmp_path: Path) -> None:
    """Worker service-link env injection remains opt-in."""
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    (config_dir / ".env").write_text(
        (
            "MINDROOM_WORKER_BACKEND=kubernetes\n"
            "MINDROOM_KUBERNETES_WORKER_IMAGE=test-image\n"
            "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME=test-pvc\n"
            "MINDROOM_KUBERNETES_WORKER_ENABLE_SERVICE_LINKS=true\n"
        ),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path)

    config = KubernetesWorkerBackendConfig.from_runtime(runtime_paths)

    assert config.enable_service_links is True


def test_kubernetes_backend_renders_configured_resources_on_worker_container(tmp_path: Path) -> None:
    """Configured resource requests/limits land on the rendered worker container."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, _core_api = _backend(
        runtime_paths=runtime_paths,
        resource_requests={"memory": "2Gi", "cpu": "500m"},
        resource_limits={"memory": "8Gi", "cpu": "2"},
    )

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    container = apps_api.created_bodies[0]["spec"]["template"]["spec"]["containers"][0]
    assert container["resources"]["requests"] == {"memory": "2Gi", "cpu": "500m"}
    assert container["resources"]["limits"] == {"memory": "8Gi", "cpu": "2"}


def test_kubernetes_worker_user_resources_apply_only_to_that_requesters_workers(tmp_path: Path) -> None:
    """A listed requester's workers merge its overrides; other workers and script runs keep their resources."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, _core_api = _backend(
        runtime_paths=runtime_paths,
        user_resources={"@alice:example.org": {"requests": {"memory": "1Gi"}, "limits": {"memory": "4Gi"}}},
    )
    alice_user_agent_key = "v1:tenant-123:user_agent:~@alice:example.org:code"
    alice_resources = {"requests": {"memory": "1Gi", "cpu": "100m"}, "limits": {"memory": "4Gi", "cpu": "500m"}}
    global_resources = {"requests": {"memory": "256Mi", "cpu": "100m"}, "limits": {"memory": "1Gi", "cpu": "500m"}}
    script_key = script_worker_key_for_run(alice_user_agent_key, f"script-{'a' * 32}")
    cases = [
        (_spec("v1:tenant-123:user:~@alice:example.org"), alice_resources),
        (_spec(alice_user_agent_key, private_agent_names=frozenset()), alice_resources),
        (_spec("v1:tenant-123:user:~@bob:example.org"), global_resources),
        (_spec(_TEST_SCOPED_WORKER_KEY_A), global_resources),
        (
            _spec(
                script_key,
                private_agent_names=frozenset(),
                state_scope_worker_key=alice_user_agent_key,
                resource_profile="large",
            ),
            backend.config.script_resource_profiles["large"],
        ),
    ]

    for spec, expected in cases:
        handle = backend.ensure_worker(spec, now=10.0)
        deployment = next(b for b in apps_api.created_bodies if b["metadata"]["name"] == handle.worker_id)
        template_spec = deployment["spec"]["template"]["spec"]
        assert template_spec["containers"][0]["resources"] == expected, spec.worker_key


def test_kubernetes_script_worker_uses_selected_bounded_resource_profile(tmp_path: Path) -> None:
    """A script profile selects configured quantities without accepting quantities from the agent."""
    profiles = {
        "small": {
            "requests": {"cpu": "100m", "memory": "256Mi"},
            "limits": {"cpu": "500m", "memory": "1Gi"},
        },
        "standard": {
            "requests": {"cpu": "250m", "memory": "512Mi"},
            "limits": {"cpu": "1", "memory": "2Gi"},
        },
        "large": {
            "requests": {"cpu": "500m", "memory": "2Gi"},
            "limits": {"cpu": "2", "memory": "8Gi"},
        },
    }
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, _core_api = _backend(
        runtime_paths=runtime_paths,
        script_resource_profiles=profiles,
    )

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A, resource_profile="large"), now=10.0)

    deployment = apps_api.created_bodies[0]
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    assert container["resources"] == profiles["large"]
    assert deployment["metadata"]["annotations"]["mindroom.ai/resource-profile"] == "large"
    assert asdict(backend.script_resource_profiles()) == {
        "default_profile": "small",
        "profiles": profiles,
    }


def test_kubernetes_backend_renders_service_links_override_in_worker_template() -> None:
    """Generated worker pod templates should carry the configured service-link setting."""
    backend, apps_api, _core_api = _backend(enable_service_links=True)

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    deployment = apps_api.created_bodies[0]
    assert deployment["spec"]["template"]["spec"]["enableServiceLinks"] is True


def test_kubernetes_backend_config_reads_worker_annotations_from_env(tmp_path: Path) -> None:
    """Worker pod annotations are configurable through runtime env."""
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    (config_dir / ".env").write_text(
        (
            "MINDROOM_WORKER_BACKEND=kubernetes\n"
            "MINDROOM_KUBERNETES_WORKER_IMAGE=test-image\n"
            "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME=test-pvc\n"
            'MINDROOM_KUBERNETES_WORKER_ANNOTATIONS_JSON={"cluster-autoscaler.kubernetes.io/safe-to-evict":"false"}\n'
        ),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path)

    config = KubernetesWorkerBackendConfig.from_runtime(runtime_paths)

    assert config.extra_annotations == {
        "cluster-autoscaler.kubernetes.io/safe-to-evict": "false",
    }


def test_kubernetes_backend_renders_configured_annotations_on_worker_pod_template(tmp_path: Path) -> None:
    """Configured annotations land on the rendered worker pod template."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, _core_api = _backend(
        runtime_paths=runtime_paths,
        extra_annotations={
            "cluster-autoscaler.kubernetes.io/safe-to-evict": "false",
            ANNOTATION_WORKER_KEY: "user-supplied-value",
            _ANNOTATION_STARTUP_MANIFEST_HASH: "user-supplied-value",
        },
    )

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    annotations = apps_api.created_bodies[0]["spec"]["template"]["metadata"]["annotations"]
    startup_manifest = _load_startup_manifest(backend, worker_key=_TEST_SCOPED_WORKER_KEY_A)
    committed_runtime = deserialize_runtime_paths(startup_manifest["runtime_paths"])
    assert annotations["cluster-autoscaler.kubernetes.io/safe-to-evict"] == "false"
    assert annotations[ANNOTATION_WORKER_KEY] == _TEST_SCOPED_WORKER_KEY_A
    assert annotations[_ANNOTATION_STARTUP_MANIFEST_HASH] == startup_manifest_sha256(
        committed_runtime,
        tool_validation_snapshot=_TEST_TOOL_VALIDATION_SNAPSHOT,
        public_runtime=True,
        eager_setup_plugins=[],
    )
    assert annotations[ANNOTATION_WORKER_KEY] != "user-supplied-value"
    assert annotations[_ANNOTATION_STARTUP_MANIFEST_HASH] != "user-supplied-value"


def test_kubernetes_backend_omits_backend_config_env_from_worker_env_and_manifest(tmp_path: Path) -> None:
    """Primary-side backend config carriers do not reach worker pods or startup manifests."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
        process_env={
            "MINDROOM_KUBERNETES_WORKER_ENV_JSON": json.dumps({"OPENAI_API_KEY": "nested-secret"}),
            "MINDROOM_KUBERNETES_WORKER_LABELS_JSON": "{}",
            "MINDROOM_KUBERNETES_WORKER_ANNOTATIONS_JSON": "{}",
            "MINDROOM_KUBERNETES_WORKER_IMAGE": "ghcr.io/mindroom-ai/mindroom:latest",
            "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME": "mindroom-storage",
            "MINDROOM_SHARED_CREDENTIALS_PATH": str(tmp_path / "primary-shared-credentials"),
            "MATRIX_HOMESERVER": "https://matrix.example.invalid",
        },
    )
    backend, apps_api, _core_api = _backend(
        runtime_paths=runtime_paths,
        extra_env={
            "HOME": "/unsafe/home",
            "MINDROOM_API_KEY": "runtime-api-key",
            "MINDROOM_CONFIG_PATH": "/unsafe/config.yaml",
            "MINDROOM_KUBERNETES_WORKER_ENV_JSON": json.dumps({"ANTHROPIC_API_KEY": "nested-secret"}),
            "MINDROOM_KUBERNETES_WORKER_AUTH_SECRET_NAME": "primary-worker-auth",
            "MINDROOM_LOCAL_CLIENT_SECRET": "runtime-client-secret",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "extra-env-token",
            "MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT": "/unsafe/root",
            "MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS": "45",
            "MINDROOM_SHARED_CREDENTIALS_PATH": "/unsafe/shared-credentials",
            "MINDROOM_STORAGE_PATH": "/unsafe/storage",
            "PATH": "/unsafe/bin",
            "VIRTUAL_ENV": "/unsafe/venv",
            "MINDROOM_WORKER_TOOL_VALUE": "visible",
        },
    )

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    container = apps_api.created_bodies[0]["spec"]["template"]["spec"]["containers"][0]
    env_values = {env["name"]: env.get("value") for env in container["env"]}
    startup_manifest = _load_startup_manifest(backend, worker_key=_TEST_SCOPED_WORKER_KEY_A)
    committed_runtime = deserialize_runtime_paths(startup_manifest["runtime_paths"])
    committed_env = dict(committed_runtime.process_env) | dict(committed_runtime.env_file_values)
    expected_worker_root = f"/app/worker/workers/{worker_dir_name(_TEST_SCOPED_WORKER_KEY_A)}"
    env_names = [env["name"] for env in container["env"]]

    for name in (
        "MINDROOM_KUBERNETES_WORKER_ENV_JSON",
        "MINDROOM_KUBERNETES_WORKER_LABELS_JSON",
        "MINDROOM_KUBERNETES_WORKER_ANNOTATIONS_JSON",
        "MINDROOM_KUBERNETES_WORKER_IMAGE",
        "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME",
        "MINDROOM_KUBERNETES_WORKER_AUTH_SECRET_NAME",
        "MINDROOM_API_KEY",
        "MINDROOM_LOCAL_CLIENT_SECRET",
    ):
        assert name not in env_values
        assert name not in committed_env

    assert env_values["MINDROOM_WORKER_TOOL_VALUE"] == "visible"
    assert committed_runtime.env_value("MINDROOM_WORKER_TOOL_VALUE") == "visible"
    assert env_values["MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS"] == "45"
    assert committed_runtime.env_value("MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS") == "45"
    assert committed_runtime.env_value("MINDROOM_SANDBOX_RUNNER_MODE") == "true"
    assert committed_runtime.env_value("MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE") == "forkserver"
    assert committed_runtime.env_value("MINDROOM_SANDBOX_RUNNER_PORT") == "8766"
    assert env_names.count("MINDROOM_SANDBOX_PROXY_TOKEN") == 1
    assert env_values["MINDROOM_SANDBOX_PROXY_TOKEN"] is None
    assert committed_runtime.env_value("MINDROOM_SANDBOX_PROXY_TOKEN") is None
    assert env_names.count("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT") == 1
    assert env_values["HOME"] == expected_worker_root
    assert env_values["MINDROOM_CONFIG_PATH"] != "/unsafe/config.yaml"
    assert env_values["MINDROOM_STORAGE_PATH"] == expected_worker_root
    assert "PATH" not in env_values
    assert "VIRTUAL_ENV" not in env_values
    assert committed_runtime.env_value("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY") == _TEST_SCOPED_WORKER_KEY_A
    assert committed_runtime.env_value("MINDROOM_SANDBOX_DEDICATED_WORKER_ROOT") == expected_worker_root
    assert committed_runtime.env_value("MINDROOM_SHARED_CREDENTIALS_PATH") == (
        f"{expected_worker_root}/.shared_credentials"
    )
    assert committed_runtime.env_value("MINDROOM_CONFIG_PATH") != "/unsafe/config.yaml"
    assert committed_runtime.env_value("MINDROOM_STORAGE_PATH") == expected_worker_root
    assert committed_runtime.env_value("MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX") == "workers"


def test_kubernetes_backend_rejects_unknown_worker_keys_for_scoped_mounts() -> None:
    """Malformed worker keys must not fall back to mounting the whole storage root."""
    backend, _apps_api, _core_api = _backend()

    with pytest.raises(WorkerBackendError, match="Unsupported worker key"):
        backend.ensure_worker(_spec("legacy-worker"), now=10.0)


def test_kubernetes_backend_requires_configured_owner_deployment_to_exist() -> None:
    """Configured owner deployments should fail closed when they cannot be resolved."""
    backend, _apps_api, _core_api = _backend(owner_deployment_name="mindroom-missing")
    assert isinstance(backend._resources.apps_api, _FakeAppsApi)
    backend._resources.apps_api.deployments.pop("mindroom-missing")

    with pytest.raises(WorkerBackendError, match="owner deployment 'mindroom-missing' was not found"):
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)


def test_kubernetes_worker_config_refuses_ssh_port() -> None:
    """A Kubernetes runner cannot serve on the sshd port."""
    with pytest.raises(WorkerBackendError, match=r"2222.*reserved.*SSH"):
        _backend(worker_port=2222)


def test_kubernetes_backend_honors_custom_worker_port() -> None:
    """Dedicated workers should wire the configured port through env, service, and probes."""
    backend, apps_api, core_api = _backend(worker_port=9777)

    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    service = core_api.created_bodies[0]
    deployment = apps_api.created_bodies[0]
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    env_values = {env["name"]: env.get("value") for env in container["env"]}

    assert handle.endpoint == f"http://{handle.worker_id}.chat.svc.cluster.local:9777/api/sandbox-runner/execute"
    assert env_values["MINDROOM_SANDBOX_RUNNER_PORT"] == "9777"
    assert service["spec"]["ports"] == [{"name": "api", "port": 9777, "targetPort": 9777}]
    assert container["ports"] == [{"containerPort": 9777, "name": "api"}]
    assert container["readinessProbe"]["httpGet"]["port"] == "api"
    assert container["livenessProbe"]["httpGet"]["port"] == "api"


@pytest.mark.parametrize(
    "worker_key",
    ["v1:tenant-123:shared:code", resolve_unscoped_worker_key(agent_name="code")],
    ids=["shared", "unscoped"],
)
def test_kubernetes_backend_mounts_only_the_workspace_for_agent_workers(tmp_path: Path, worker_key: str) -> None:
    """Shared and unscoped dedicated workers mount their agent workspace, never the agent state root above it."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)

    backend.ensure_worker(_spec(worker_key), now=10.0)

    deployment = apps_api.created_bodies[0]
    volume_mounts = deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    mount_paths = {mount["mountPath"]: mount.get("subPath") for mount in volume_mounts}
    expected_worker_root = f"/app/worker/workers/{worker_dir_name(worker_key)}"

    assert {path: subpath for path, subpath in mount_paths.items() if subpath and subpath.startswith("agents")} == {
        "/app/worker/agents/code/workspace": "agents/code/workspace",
    }
    assert next(mount for mount in volume_mounts if mount["mountPath"] == "/app/worker/agents/code/workspace") == {
        "name": "worker-storage",
        "mountPath": "/app/worker/agents/code/workspace",
        "subPath": "agents/code/workspace",
    }
    # The primary creates the shared workspace before kubelet could create it as root.
    assert (runtime_paths.storage_root / "agents" / "code" / "workspace").is_dir()
    assert mount_paths[expected_worker_root] == f"workers/{worker_dir_name(worker_key)}"
    assert "/app/worker/credentials" not in mount_paths
    assert "/app/worker/.shared_credentials" not in mount_paths
    assert "/app/worker/agents" not in mount_paths

    container = deployment["spec"]["template"]["spec"]["containers"][0]
    env_values = {env["name"]: env.get("value") for env in container["env"]}
    assert env_values["MINDROOM_STORAGE_PATH"] == expected_worker_root
    assert env_values["MINDROOM_SHARED_CREDENTIALS_PATH"] == f"{expected_worker_root}/.shared_credentials"


def test_kubernetes_backend_mounts_assigned_knowledge_outside_shared_agent_root_read_only(tmp_path: Path) -> None:
    """Assigned knowledge under shared storage should be visible without widening agent storage."""
    storage_root = tmp_path / "storage"
    knowledge_root = storage_root / "knowledge" / "shared-docs"
    knowledge_root.mkdir(parents=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
agents:
  code:
    display_name: Code
    role: Code test
    model: default
    worker_scope: shared
    knowledge_bases: [shared_docs]
knowledge_bases:
  shared_docs:
    path: ./storage/knowledge/shared-docs
    include_patterns: [docs/**/*.md]
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    deployment = apps_api.created_bodies[0]
    volume_mounts = deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    knowledge_mount = next(
        mount for mount in volume_mounts if mount["mountPath"] == "/app/worker/knowledge/shared-docs"
    )
    assert knowledge_mount == {
        "name": "worker-storage",
        "mountPath": "/app/worker/knowledge/shared-docs",
        "subPath": "knowledge/shared-docs",
        "readOnly": True,
    }


@pytest.mark.parametrize(
    ("source", "planted"),
    [
        ("agents/other/workspace/docs", "link"),
        ("agents/other/workspace/docs", "directory"),
        ("workers/other/docs", "directory"),
        ("shared_directories/other/report/docs", "directory"),
        ("knowledge/docs", "link"),
    ],
)
def test_kubernetes_backend_never_mounts_knowledge_another_worker_could_redirect(
    tmp_path: Path,
    source: str,
    planted: str,
) -> None:
    """Knowledge is planned from its configured path: never through a link, never inside what other workers write."""
    storage_root = tmp_path / "storage"
    victim = storage_root / "private_instances" / "someone" / "data"
    victim.mkdir(parents=True)
    docs = storage_root / source
    docs.parent.mkdir(parents=True)
    if planted == "link":
        docs.symlink_to(victim, target_is_directory=True)
    else:
        docs.mkdir()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "agents:\n"
        "  code:\n    display_name: Code\n    worker_scope: shared\n    knowledge_bases: [docs]\n"
        "  other:\n    display_name: Other\n    worker_scope: shared\n"
        f"knowledge_bases:\n  docs:\n    path: ${{MINDROOM_STORAGE_PATH}}/{source}\n"
        "models:\n  default:\n    provider: openai\n    id: test-model\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)

    with capture_logs() as logs:
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    subpaths = {str(mount["subPath"]) for mount in _storage_mounts(apps_api.created_bodies[0]).values()}
    assert not any(subpath.startswith(("private_instances", "agents/other", source)) for subpath in subpaths)
    assert any(entry["log_level"] in {"warning", "error"} and "knowledge" in entry["event"] for entry in logs)


def test_kubernetes_backend_normalizes_knowledge_paths_and_logs_skipped_ones(tmp_path: Path) -> None:
    """A configured path with ``..`` still mounts, and a source outside worker storage is skipped with a warning."""
    storage_root = tmp_path / "storage"
    (storage_root / "knowledge" / "docs").mkdir(parents=True)
    outside = tmp_path / "outside-docs"
    outside.mkdir()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "agents:\n  code:\n    display_name: Code\n    worker_scope: shared\n    knowledge_bases: [docs, outside]\n"
        "knowledge_bases:\n  docs:\n    path: ./config-dir/../storage/knowledge/docs\n"
        f"  outside:\n    path: {outside}\n"
        "models:\n  default:\n    provider: openai\n    id: test-model\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)

    with capture_logs() as logs:
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert _storage_mounts(apps_api.created_bodies[0])["/app/worker/knowledge/docs"]["subPath"] == "knowledge/docs"
    assert any(entry.get("knowledge_base") == "outside" for entry in logs if entry["log_level"] == "warning")


def test_kubernetes_backend_projects_shared_agent_for_narrower_user_agent_worker(tmp_path: Path) -> None:
    """A script-isolated worker should retain its shared agent's state and assigned knowledge."""
    storage_root = tmp_path / "storage"
    knowledge_root = storage_root / "knowledge" / "watcher-docs"
    knowledge_root.mkdir(parents=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
agents:
  watcher:
    display_name: Watcher
    role: Watcher test
    model: default
    worker_scope: shared
    knowledge_bases: [watcher_docs]
knowledge_bases:
  watcher_docs:
    path: {knowledge_root}
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    worker_key = "v1:tenant-123:user_agent:@alice:example.org:watcher"

    backend.ensure_worker(
        _spec(worker_key, private_agent_names=frozenset()),
        now=10.0,
    )

    deployment = apps_api.created_bodies[0]
    mount_paths = {
        mount["mountPath"] for mount in deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    }
    assert "/app/worker/agents/watcher/workspace" in mount_paths
    assert "/app/worker/agents/watcher" not in mount_paths
    assert "/app/worker/knowledge/watcher-docs" in mount_paths


def test_kubernetes_backend_matches_normalized_agent_name_for_knowledge_mount(tmp_path: Path) -> None:
    """Knowledge selection should match the normalized agent name encoded in a worker key."""
    storage_root = tmp_path / "storage"
    knowledge_root = storage_root / "knowledge" / "shared-docs"
    knowledge_root.mkdir(parents=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
agents:
  My_Agent_:
    display_name: Code
    role: Code test
    model: default
    worker_scope: shared
    knowledge_bases: [shared_docs]
knowledge_bases:
  shared_docs:
    path: {knowledge_root}
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    worker_key = "v1:tenant-123:shared:My_Agent"

    backend.ensure_worker(_spec(worker_key), now=10.0)

    deployment = apps_api.created_bodies[0]
    volume_mounts = deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    assert any(mount.get("subPath") == "knowledge/shared-docs" for mount in volume_mounts)


def test_kubernetes_backend_rejects_ambiguous_normalized_agent_names(tmp_path: Path) -> None:
    """A worker key must never select one arbitrary agent from a normalized-name collision."""
    knowledge_root = tmp_path / "knowledge"
    knowledge_root.mkdir()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
agents:
  _My_Agent:
    display_name: First
    model: default
    worker_scope: shared
    knowledge_bases: [shared_docs]
  My_Agent:
    display_name: Second
    model: default
    worker_scope: shared
    knowledge_bases: [shared_docs]
knowledge_bases:
  shared_docs:
    path: {knowledge_root}
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=tmp_path / "storage")
    backend, _apps_api, _core_api = _backend(runtime_paths=runtime_paths)

    with pytest.raises(WorkerBackendError, match="ambiguous normalized agent name"):
        backend.ensure_worker(_spec("v1:tenant-123:shared:My_Agent"), now=10.0)


def test_kubernetes_backend_does_not_duplicate_knowledge_already_visible_in_agent_root(tmp_path: Path) -> None:
    """Knowledge below an existing scoped mount should use that mount without a nested duplicate."""
    storage_root = tmp_path / "storage"
    knowledge_root = storage_root / "agents" / "code" / "workspace" / "knowledge"
    knowledge_root.mkdir(parents=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
agents:
  code:
    display_name: Code
    role: Code test
    model: default
    worker_scope: shared
    knowledge_bases: [workspace_docs]
knowledge_bases:
  workspace_docs:
    path: {knowledge_root}
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    deployment = apps_api.created_bodies[0]
    volume_mounts = deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    mount_paths = [mount["mountPath"] for mount in volume_mounts]
    assert "/app/worker/agents/code/workspace" in mount_paths
    assert "/app/worker/agents/code/workspace/knowledge" not in mount_paths


def _write_code_agent_knowledge_config(tmp_path: Path, knowledge_path: Path) -> RuntimePaths:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
agents:
  code:
    display_name: Code
    role: Code test
    model: default
    worker_scope: shared
    knowledge_bases: [agent_docs]
knowledge_bases:
  agent_docs:
    path: {knowledge_path}
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    return resolve_primary_runtime_paths(config_path=config_path, storage_path=tmp_path / "storage")


def test_kubernetes_drift_check_never_creates_workspace_mount_sources(tmp_path: Path) -> None:
    """Planning a pod template only reads storage; directories are created at ensure time alone."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    backend, _apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    worker_key = "v1:tenant-123:shared:code"
    handle = backend.ensure_worker(_spec(worker_key), now=10.0)
    agent_root = runtime_paths.storage_root / "agents" / "code"
    shutil.rmtree(agent_root)
    before = sorted(runtime_paths.storage_root.rglob("*"))
    deployment = backend._resources.read_deployment(handle.worker_id)
    assert deployment is not None

    assert backend._resources.deployment_template_drifted(
        deployment,
        worker_key=worker_key,
        worker_id=handle.worker_id,
        state_subpath=backend._state_subpath(worker_key),
        launch=_launch_of(backend),
        private_agent_names=None,
    )

    assert not agent_root.exists()
    assert sorted(runtime_paths.storage_root.rglob("*")) == before


def test_kubernetes_backend_mounts_knowledge_beside_the_workspace_read_only(tmp_path: Path) -> None:
    """Knowledge in the agent state root but outside the workspace stays visible, read-only."""
    knowledge_root = tmp_path / "storage" / "agents" / "code" / "knowledge"
    knowledge_root.mkdir(parents=True)
    backend, apps_api, _core_api = _backend(runtime_paths=_write_code_agent_knowledge_config(tmp_path, knowledge_root))

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    volume_mounts = apps_api.created_bodies[0]["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    agent_mounts = [mount for mount in volume_mounts if str(mount.get("subPath", "")).startswith("agents/")]
    assert agent_mounts == [
        {
            "name": "worker-storage",
            "mountPath": "/app/worker/agents/code/workspace",
            "subPath": "agents/code/workspace",
        },
        {
            "name": "worker-storage",
            "mountPath": "/app/worker/agents/code/knowledge",
            "subPath": "agents/code/knowledge",
            "readOnly": True,
        },
    ]


def test_kubernetes_backend_rejects_knowledge_containing_the_workspace(tmp_path: Path) -> None:
    """Knowledge rooted at the agent state root would re-expose it, so it fails closed."""
    agent_root = tmp_path / "storage" / "agents" / "code"
    agent_root.mkdir(parents=True)
    backend, apps_api, _core_api = _backend(runtime_paths=_write_code_agent_knowledge_config(tmp_path, agent_root))

    with pytest.raises(WorkerBackendError, match="knowledge mount overlaps existing mountPath"):
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert apps_api.created_bodies == []


def test_kubernetes_backend_rejects_knowledge_mount_containing_scoped_storage(tmp_path: Path) -> None:
    """A broad knowledge mount must not shadow scoped mounts or expose sibling storage."""
    storage_root = tmp_path / "storage"
    storage_root.mkdir()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
agents:
  code:
    display_name: Code
    role: Code test
    model: default
    worker_scope: shared
    knowledge_bases: [unsafe_root]
knowledge_bases:
  unsafe_root:
    path: {storage_root}
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)

    with pytest.raises(WorkerBackendError, match="knowledge mount overlaps existing mountPath"):
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert apps_api.created_bodies == []


def test_kubernetes_backend_rejects_overlapping_assigned_knowledge_mounts(tmp_path: Path) -> None:
    """Nested assigned sources should fail closed even if raw config bypassed typed validation."""
    storage_root = tmp_path / "storage"
    parent_root = storage_root / "knowledge" / "project"
    child_root = parent_root / "docs"
    child_root.mkdir(parents=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
agents:
  code:
    display_name: Code
    role: Code test
    model: default
    worker_scope: shared
    knowledge_bases: [project, project_docs]
knowledge_bases:
  project:
    path: {parent_root}
  project_docs:
    path: {storage_root / "knowledge" / "other"}
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    validated = load_config(runtime_paths)
    unvalidated_knowledge = {
        **validated.knowledge_bases,
        "project_docs": validated.knowledge_bases["project_docs"].model_copy(update={"path": str(child_root)}),
    }
    backend, apps_api, _core_api = _backend(
        runtime_paths=runtime_paths,
        applied_config=validated.model_copy(update={"knowledge_bases": unvalidated_knowledge}),
    )

    with pytest.raises(WorkerBackendError, match="knowledge mount paths overlap") as exc_info:
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert "/app/worker/knowledge/project" in str(exc_info.value)
    assert "/app/worker/knowledge/project/docs" in str(exc_info.value)
    assert apps_api.created_bodies == []


@pytest.mark.parametrize("knowledge_dir", ["tmp", "tmp/docs"])
def test_kubernetes_backend_rejects_knowledge_mount_overlapping_tmp_mount(tmp_path: Path, knowledge_dir: str) -> None:
    """Knowledge mounts must not overlap the fixed /tmp mount, which is not on the storage PVC."""
    storage_root = tmp_path / "storage"
    knowledge_root = storage_root / knowledge_dir
    knowledge_root.mkdir(parents=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
agents:
  code:
    display_name: Code
    role: Code test
    model: default
    worker_scope: shared
    knowledge_bases: [unsafe_docs]
knowledge_bases:
  unsafe_docs:
    path: {knowledge_root}
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths, storage_mount_path="/")

    with pytest.raises(WorkerBackendError, match="knowledge mount overlaps existing mountPath"):
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert apps_api.created_bodies == []


def test_kubernetes_backend_does_not_mount_unassigned_knowledge(tmp_path: Path) -> None:
    """Configured knowledge must stay hidden unless assigned to an agent addressed by the worker."""
    storage_root = tmp_path / "storage"
    assigned_root = storage_root / "knowledge" / "assigned"
    unassigned_root = storage_root / "knowledge" / "unassigned"
    assigned_root.mkdir(parents=True)
    unassigned_root.mkdir(parents=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
agents:
  code:
    display_name: Code
    role: Code test
    model: default
    worker_scope: shared
    knowledge_bases: [assigned_docs]
knowledge_bases:
  assigned_docs:
    path: {assigned_root}
  unassigned_docs:
    path: {unassigned_root}
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    deployment = apps_api.created_bodies[0]
    mount_paths = {
        mount["mountPath"] for mount in deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    }
    assert "/app/worker/knowledge/assigned" in mount_paths
    assert "/app/worker/knowledge/unassigned" not in mount_paths


def test_kubernetes_backend_ignores_assigned_knowledge_outside_worker_storage(tmp_path: Path) -> None:
    """Unsupported sources outside the shared PVC should not change existing scoped mounts."""
    storage_root = tmp_path / "storage"
    external_root = tmp_path / "external-docs"
    external_root.mkdir()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
agents:
  code:
    display_name: Code
    role: Code test
    model: default
    worker_scope: shared
    knowledge_bases: [external_docs]
knowledge_bases:
  external_docs:
    path: {external_root}
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    deployment = apps_api.created_bodies[0]
    volume_mounts = deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    mount_paths = {mount["mountPath"] for mount in volume_mounts}
    expected_worker_root = f"/app/worker/workers/{worker_dir_name(_TEST_SCOPED_WORKER_KEY_A)}"
    assert mount_paths == {
        "/app/worker/agents/code/workspace",
        expected_worker_root,
        f"{expected_worker_root}/.shared_credentials",
        f"{expected_worker_root}/.runtime",
        "/tmp",  # noqa: S108
    }


def test_kubernetes_backend_user_worker_mounts_knowledge_for_all_addressed_agents(tmp_path: Path) -> None:
    """One user-scoped worker should see assignments from user-scoped agents, not other scopes."""
    storage_root = tmp_path / "storage"
    for dirname in ("alpha", "beta", "gamma"):
        (storage_root / "knowledge" / dirname).mkdir(parents=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
agents:
  alpha:
    display_name: Alpha
    role: Alpha test
    model: default
    worker_scope: user
    knowledge_bases: [alpha_docs]
  beta:
    display_name: Beta
    role: Beta test
    model: default
    worker_scope: user
    knowledge_bases: [beta_docs]
  gamma:
    display_name: Gamma
    role: Gamma test
    model: default
    worker_scope: shared
    knowledge_bases: [gamma_docs]
knowledge_bases:
  alpha_docs:
    path: {storage_root / "knowledge" / "alpha"}
  beta_docs:
    path: {storage_root / "knowledge" / "beta"}
  gamma_docs:
    path: {storage_root / "knowledge" / "gamma"}
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    worker_key = "v1:tenant-123:user:@alice:example.org"

    backend.ensure_worker(_spec(worker_key), now=10.0)

    deployment = apps_api.created_bodies[0]
    mount_paths = {
        mount["mountPath"] for mount in deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    }
    assert "/app/worker/knowledge/alpha" in mount_paths
    assert "/app/worker/knowledge/beta" in mount_paths
    assert "/app/worker/knowledge/gamma" not in mount_paths


def test_kubernetes_backend_recreates_worker_when_knowledge_mounts_change(tmp_path: Path) -> None:
    """Knowledge mount changes must alter the pod-template hash and recreate a stale Deployment."""
    storage_root = tmp_path / "storage"
    knowledge_root = storage_root / "knowledge" / "shared-docs"
    knowledge_root.mkdir(parents=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
agents:
  code:
    display_name: Code
    role: Code test
    model: default
    worker_scope: shared
knowledge_bases:
  shared_docs:
    path: {knowledge_root}
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    initial_hash = apps_api.created_bodies[0]["metadata"]["annotations"][ANNOTATION_TEMPLATE_HASH]

    config_path.write_text(
        f"""
agents:
  code:
    display_name: Code
    role: Code test
    model: default
    worker_scope: shared
    knowledge_bases: [shared_docs]
knowledge_bases:
  shared_docs:
    path: {knowledge_root}
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    updated_backend, _updated_apps_api, _updated_core_api = _backend(runtime_paths=runtime_paths)
    updated_backend._resources.apps_api = apps_api
    updated_backend._resources.core_api = core_api
    updated_backend._resources.api_exception_cls = _FakeApiError

    updated_backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=20.0)

    recreated = apps_api.created_bodies[-1]
    updated_hash = recreated["metadata"]["annotations"][ANNOTATION_TEMPLATE_HASH]
    assert apps_api.deleted_names == [recreated["metadata"]["name"]]
    assert updated_hash != initial_hash
    volume_mounts = recreated["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    assert any(mount.get("subPath") == "knowledge/shared-docs" for mount in volume_mounts)


def test_kubernetes_backend_uses_custom_worker_prefix_for_storage_path() -> None:
    """Custom worker prefixes should only affect the dedicated worker storage root."""
    backend, apps_api, _core_api = _backend(storage_subpath_prefix="sandbox-workers")
    worker_key = "v1:tenant-123:shared:code"

    backend.ensure_worker(_spec(worker_key), now=10.0)

    deployment = apps_api.created_bodies[0]
    env_values = {
        env["name"]: env.get("value") for env in deployment["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    expected_worker_root = f"/app/worker/sandbox-workers/{worker_dir_name(worker_key)}"

    assert env_values["MINDROOM_STORAGE_PATH"] == expected_worker_root


def test_kubernetes_backend_mounts_primary_written_directories_read_only() -> None:
    """Worker code must not be able to rewrite or relink the credential mirror or the startup manifest."""
    backend, apps_api, _core_api = _backend()
    worker_key = "v1:tenant-123:shared:code"

    backend.ensure_worker(_spec(worker_key), now=10.0)

    deployment = apps_api.created_bodies[0]
    volume_mounts = deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    mounts_by_path = {mount["mountPath"]: mount for mount in volume_mounts}
    expected_worker_root = f"/app/worker/workers/{worker_dir_name(worker_key)}"

    assert mounts_by_path[expected_worker_root].get("readOnly") is None
    for dirname in (".shared_credentials", ".runtime"):
        assert mounts_by_path[f"{expected_worker_root}/{dirname}"] == {
            "name": mounts_by_path[expected_worker_root]["name"],
            "mountPath": f"{expected_worker_root}/{dirname}",
            "subPath": f"workers/{worker_dir_name(worker_key)}/{dirname}",
            "readOnly": True,
        }


def test_kubernetes_backend_refuses_symlinked_startup_manifest_directory(tmp_path: Path) -> None:
    """A `.runtime` link planted by an older worker must never redirect the primary's manifest write."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    victim = tmp_path / "victim"
    victim.mkdir()
    runtime_dir = worker_root_path(runtime_paths.storage_root, _TEST_SCOPED_WORKER_KEY_A) / ".runtime"
    runtime_dir.parent.mkdir(parents=True)
    runtime_dir.symlink_to(victim, target_is_directory=True)

    with pytest.raises(WorkerBackendError, match="real directory"):
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert list(victim.iterdir()) == []
    assert apps_api.created_bodies == []


def test_kubernetes_backend_prepares_mirror_before_applying_deployment(tmp_path: Path) -> None:
    """Kubelet must find a primary-owned mirror directory, never a planted link, when it mounts the pod."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "storage",
    )
    backend, _apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    mirror = worker_root_path(runtime_paths.storage_root, _TEST_SCOPED_WORKER_KEY_A) / ".shared_credentials"
    mirror.parent.mkdir(parents=True)
    mirror.symlink_to(runtime_paths.storage_root / "credentials", target_is_directory=True)
    apply_deployment = backend._resources.apply_deployment
    mirror_states: list[tuple[bool, bool]] = []

    def record_mirror_then_apply(**kwargs: object) -> object:
        mirror_states.append((mirror.is_symlink(), mirror.is_dir()))
        return apply_deployment(**kwargs)

    backend._resources.apply_deployment = record_mirror_then_apply

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert mirror_states == [(False, True)]


def test_kubernetes_backend_user_scope_mounts_only_user_scope_agent_roots(tmp_path: Path) -> None:
    """User-scope workers must not mount the agents tree or agent roots on other scopes."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
agents:
  alpha:
    display_name: Alpha
    role: Alpha test
    model: default
    worker_scope: user
  beta:
    display_name: Beta
    role: Beta test
    model: default
    worker_scope: shared
  gamma:
    display_name: Gamma
    role: Gamma test
    model: default
  delta:
    display_name: Delta
    role: Delta test
    model: default
    worker_scope: user_agent
  epsilon:
    display_name: Epsilon
    role: Epsilon test
    model: default
    private:
      per: user
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=tmp_path / "storage")
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    worker_key = "v1:tenant-123:user:~@alice:example.org"

    backend.ensure_worker(_spec(worker_key), now=10.0)

    deployment = apps_api.created_bodies[0]
    volume_mounts = deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    mount_paths = {mount["mountPath"]: mount.get("subPath") for mount in volume_mounts}
    expected_worker_root = f"/app/worker/workers/{worker_dir_name(worker_key)}"
    expected_private_root = f"/app/worker/private_instances/{worker_dir_name(worker_key)}"

    agent_mounts = {
        path: sub_path
        for path, sub_path in mount_paths.items()
        if path.startswith("/app/worker/agents") or (sub_path or "").startswith("agents")
    }
    assert agent_mounts == {"/app/worker/agents/alpha/workspace": "agents/alpha/workspace"}
    # The per-user private agent has no workspace yet, so nothing below its scope is mounted or created.
    assert not any("private_instances" in (sub_path or "") for sub_path in mount_paths.values())
    assert not (runtime_paths.storage_root / "private_instances").exists()
    assert mount_paths[expected_worker_root] == f"workers/{worker_dir_name(worker_key)}"
    assert "/app/worker/credentials" not in mount_paths
    assert "/app/worker/.shared_credentials" not in mount_paths

    ensure_private_instance_identity(
        runtime_paths.storage_root,
        worker_key=worker_key,
        requester_id="@alice:example.org",
    )
    private_workspace = (
        private_instance_scope_root_path(runtime_paths.storage_root, worker_key) / "epsilon" / "epsilon_data"
    )
    private_workspace.mkdir(parents=True)
    backend.ensure_worker(_spec(worker_key), now=20.0)

    volume_mounts = apps_api.created_bodies[-1]["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    private_mounts = {
        mount["mountPath"]: mount["subPath"]
        for mount in volume_mounts
        if "private_instances" in str(mount.get("subPath"))
    }
    assert private_mounts == {
        f"{expected_private_root}/epsilon/epsilon_data": f"private_instances/{worker_dir_name(worker_key)}/epsilon/epsilon_data",
    }


def test_kubernetes_backend_user_agent_mounts_require_explicit_private_visibility(tmp_path: Path) -> None:
    """User-agent mounts should fail closed without explicit private visibility."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    backend, _apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    worker_key = resolve_worker_key(
        "user_agent",
        ToolExecutionIdentity(
            channel="matrix",
            agent_name="mind",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
            tenant_id="tenant-123",
        ),
        agent_name="mind",
    )

    with pytest.raises(WorkerBackendError, match="user_agent workers require explicit private-agent visibility"):
        backend.ensure_worker(_spec(worker_key), now=10.0)


def test_kubernetes_backend_rejects_private_user_agent_worker_without_target_visibility(tmp_path: Path) -> None:
    """Private user-agent workers must fail closed until the targeted private agent is explicitly visible."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
agents:
  alpha:
    display_name: Alpha
    role: Alpha test
    model: default
    private:
      per: user_agent
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    worker_key = resolve_worker_key(
        "user_agent",
        ToolExecutionIdentity(
            channel="matrix",
            agent_name="alpha",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
            tenant_id="tenant-123",
        ),
        agent_name="alpha",
    )

    with pytest.raises(WorkerBackendError, match="missing from explicit private-agent visibility"):
        backend.ensure_worker(_spec(worker_key, private_agent_names=frozenset()), now=10.0)
    assert apps_api.created_bodies == []


def _storage_mounts(body: dict[str, object]) -> dict[str, dict[str, object]]:
    volume_mounts = body["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    return {mount["mountPath"]: mount for mount in volume_mounts if mount["name"] == "worker-storage"}


def test_kubernetes_backend_user_agent_mounts_only_the_existing_private_workspace(tmp_path: Path) -> None:
    """A private user-agent worker mounts its private workspace, never the scope or state root holding the identity."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    worker_key = "v1:tenant-123:user_agent:~@alice:localhost:mind"
    spec = _spec(worker_key, private_agent_names=frozenset({"mind"}))
    scope_root = private_instance_scope_root_path(backend.storage_root, worker_key)

    backend.ensure_worker(spec, now=10.0)

    # Before the primary materializes the workspace nothing private is mounted, and the
    # scope stays absent so its identity record can still be written first.
    assert not any(
        "private_instances" in str(mount.get("subPath"))
        for mount in _storage_mounts(apps_api.created_bodies[-1]).values()
    )
    assert "/app/worker/agents/mind/workspace" not in _storage_mounts(apps_api.created_bodies[-1])
    assert not scope_root.exists()

    _materialize_private_workspace(backend.storage_root, worker_key, "@alice:localhost")
    backend.ensure_worker(spec, now=20.0)

    private_mounts = {
        path: mount
        for path, mount in _storage_mounts(apps_api.created_bodies[-1]).items()
        if "private_instances" in path
    }
    assert private_mounts == {
        f"/app/worker/private_instances/{scope_root.name}/mind/mind_data": {
            "name": "worker-storage",
            "mountPath": f"/app/worker/private_instances/{scope_root.name}/mind/mind_data",
            "subPath": f"private_instances/{scope_root.name}/mind/mind_data",
        },
    }


def test_kubernetes_backend_never_mounts_a_linked_workspace(tmp_path: Path) -> None:
    """A workspace, or a directory above it, replaced by a link is left unmounted instead of followed."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    worker_key = "v1:tenant-123:user_agent:~@mallory:localhost:mind"
    victim_key = "v1:tenant-123:user_agent:~@alice:localhost:mind"
    for key, requester in ((worker_key, "@mallory:localhost"), (victim_key, "@alice:localhost")):
        _materialize_private_workspace(backend.storage_root, key, requester)
    attacker_agent_root = private_instance_scope_root_path(backend.storage_root, worker_key) / "mind"
    attacker_agent_root.rename(attacker_agent_root.with_name("mind-moved"))
    attacker_agent_root.symlink_to(private_instance_scope_root_path(backend.storage_root, victim_key) / "mind")

    with capture_logs() as logs:
        backend.ensure_worker(_spec(worker_key, private_agent_names=frozenset({"mind"})), now=10.0)

    assert not any("private_instances" in path for path in _storage_mounts(apps_api.created_bodies[-1]))
    assert any(entry["log_level"] == "warning" and "link" in entry["event"] for entry in logs)


def test_kubernetes_backend_historical_mount_uses_canonical_pvc_source(tmp_path: Path) -> None:
    """Both worker destinations bind the real canonical directory on the PVC."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    worker_key = "v1:default:user_agent:~@alice:example.org:mind"
    _materialize_private_workspace(backend.storage_root, worker_key, "@alice:example.org")
    canonical = private_instance_scope_root_path(backend.storage_root, worker_key)
    legacy = private_instance_scope_root_path(backend.storage_root, "v1:default:user_agent:@alice:example.org:mind")
    legacy.symlink_to(canonical.name, target_is_directory=True)

    backend.ensure_worker(_spec(worker_key, private_agent_names=frozenset({"mind"})), now=10.0)

    deployment = apps_api.created_bodies[0]
    mounts = deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    assert {
        (mount["mountPath"], mount["subPath"]) for mount in mounts if "/private_instances/" in mount["mountPath"]
    } == {
        (
            f"/app/worker/private_instances/{canonical.name}/mind/mind_data",
            f"private_instances/{canonical.name}/mind/mind_data",
        ),
        (
            f"/app/worker/private_instances/{legacy.name}/mind/mind_data",
            f"private_instances/{canonical.name}/mind/mind_data",
        ),
    }
    assert all(mount["mountPath"] != "/app/worker/private_instances" for mount in mounts)


def test_kubernetes_script_worker_mounts_the_owning_private_workspace(tmp_path: Path) -> None:
    """A script worker mounts only its owning scope's private workspace, not the scope or identity record."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    state_scope_worker_key = "v1:tenant-123:user_agent:~@alice:localhost:mind"
    run_id = f"script-{'a' * 32}"
    worker_key = script_worker_key_for_run(state_scope_worker_key, run_id)
    _materialize_private_workspace(backend.storage_root, state_scope_worker_key, "@alice:localhost")

    backend.ensure_worker(
        _spec(
            worker_key,
            private_agent_names=frozenset({"mind"}),
            state_scope_worker_key=state_scope_worker_key,
        ),
        now=10.0,
    )

    deployment = apps_api.created_bodies[0]
    volume_mounts = deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    mount_paths = {mount["mountPath"]: mount.get("subPath") for mount in volume_mounts}
    expected_private_root = f"/app/worker/private_instances/{worker_dir_name(state_scope_worker_key)}"
    expected_private_subpath = f"private_instances/{worker_dir_name(state_scope_worker_key)}"
    expected_run_root = f"/app/worker/workers/{worker_dir_name(worker_key)}"

    assert deployment["metadata"]["annotations"][_ANNOTATION_STATE_SCOPE_WORKER_KEY] == state_scope_worker_key
    assert expected_private_root not in mount_paths
    assert {path: subpath for path, subpath in mount_paths.items() if "private_instances" in path} == {
        f"{expected_private_root}/mind/mind_data": f"{expected_private_subpath}/mind/mind_data",
    }
    assert mount_paths[expected_run_root] == f"workers/{worker_dir_name(worker_key)}"
    assert f"private_instances/{worker_dir_name(worker_key)}/mind" not in set(mount_paths.values())


def test_kubernetes_subagent_worker_mounts_its_normal_workers_private_workspace(tmp_path: Path) -> None:
    """A subagent's own worker mounts the private workspace of its normal worker, and its own worker root."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    state_scope_worker_key = "v1:tenant-123:user_agent:~@alice:localhost:mind"
    worker_key = subagent_worker_key(state_scope_worker_key, "b" * 32)
    _materialize_private_workspace(backend.storage_root, state_scope_worker_key, "@alice:localhost")

    backend.ensure_worker(
        _spec(
            worker_key,
            private_agent_names=frozenset({"mind"}),
            state_scope_worker_key=state_scope_worker_key,
            resource_profile="large",
        ),
        now=10.0,
    )

    deployment = apps_api.created_bodies[0]
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    mount_paths = {mount["mountPath"]: mount.get("subPath") for mount in container["volumeMounts"]}
    expected_private_root = f"/app/worker/private_instances/{worker_dir_name(state_scope_worker_key)}"
    expected_private_subpath = f"private_instances/{worker_dir_name(state_scope_worker_key)}"

    assert {path: subpath for path, subpath in mount_paths.items() if "private_instances" in path} == {
        f"{expected_private_root}/mind/mind_data": f"{expected_private_subpath}/mind/mind_data",
    }
    assert mount_paths[f"/app/worker/workers/{worker_dir_name(worker_key)}"] == f"workers/{worker_dir_name(worker_key)}"
    assert container["resources"] == backend.config.script_resource_profiles["large"]


def test_kubernetes_script_worker_rejects_an_unrelated_state_scope() -> None:
    """A worker spec cannot use the state-scope field to mount another identity's files."""
    backend, apps_api, _core_api = _backend()
    state_scope_worker_key = "v1:tenant-123:user_agent:@alice:example.org:mind"
    worker_key = script_worker_key_for_run(state_scope_worker_key, f"script-{'a' * 32}")

    with pytest.raises(WorkerBackendError, match="does not own the requested worker key"):
        backend.ensure_worker(
            _spec(
                worker_key,
                private_agent_names=frozenset({"mind"}),
                state_scope_worker_key="v1:tenant-123:user_agent:@mallory:example.org:mind",
            ),
            now=10.0,
        )

    assert apps_api.created_bodies == []


def _materialize_private_workspace(
    storage_root: Path,
    worker_key: str,
    requester_id: str,
    agent_name: str = "mind",
) -> Path:
    ensure_private_instance_identity(storage_root, worker_key=worker_key, requester_id=requester_id)
    workspace = private_instance_scope_root_path(storage_root, worker_key) / agent_name / f"{agent_name}_data"
    workspace.mkdir(parents=True)
    return workspace


@pytest.mark.parametrize("materialized", ["after_ready_then_touched", "during_cold_start"])
def test_kubernetes_user_worker_mounts_a_private_workspace_that_materializes_later(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    materialized: str,
) -> None:
    """The ready cache compares the mounts the pod got, so a workspace created after planning recreates the pod."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "agents:\n  notes:\n    display_name: Notes\n    private:\n      per: user\n"
        "models:\n  default:\n    provider: openai\n    id: test-model\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=tmp_path / "storage")
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    worker_key = "v1:tenant-123:user:~@alice:localhost"
    workspace = private_instance_scope_root_path(backend.storage_root, worker_key) / "notes" / "notes_data"
    mount_path = f"/app/worker/{workspace.relative_to(backend.storage_root).as_posix()}"
    if materialized == "during_cold_start":
        wait_for_ready = backend._resources.wait_for_ready

        def materialize_while_starting(*args: object, **kwargs: object) -> object:
            workspace.mkdir(parents=True, exist_ok=True)
            return wait_for_ready(*args, **kwargs)

        monkeypatch.setattr(backend._resources, "wait_for_ready", materialize_while_starting)

    backend.ensure_worker(_spec(worker_key), now=10.0)
    assert mount_path not in _storage_mounts(apps_api.created_bodies[-1])
    if materialized == "after_ready_then_touched":
        workspace.mkdir(parents=True)
        backend.touch_worker(worker_key, now=15.0)
    backend.ensure_worker(_spec(worker_key), now=20.0)

    assert len(apps_api.created_bodies) == 2
    assert mount_path in _storage_mounts(apps_api.created_bodies[-1])


def test_kubernetes_failure_from_a_replaced_pod_never_stops_its_replacement(tmp_path: Path) -> None:
    """A request that failed on the pod a workspace change replaced must not scale down the new Deployment."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "agents:\n  notes:\n    display_name: Notes\n    private:\n      per: user\n"
        "models:\n  default:\n    provider: openai\n    id: test-model\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=tmp_path / "storage")
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    worker_key = "v1:tenant-123:user:~@alice:localhost"
    old_handle = backend.ensure_worker(_spec(worker_key), now=10.0)
    (private_instance_scope_root_path(backend.storage_root, worker_key) / "notes" / "notes_data").mkdir(parents=True)
    new_handle = backend.ensure_worker(_spec(worker_key), now=20.0)
    assert new_handle.startup_count != old_handle.startup_count

    backend.record_failure(worker_key, "connection reset", now=21.0, startup_count=old_handle.startup_count)
    assert apps_api.deployments[new_handle.worker_id].spec.replicas == 1

    backend.record_failure(worker_key, "runner crashed", now=22.0, startup_count=new_handle.startup_count)
    assert apps_api.deployments[new_handle.worker_id].spec.replicas == 0


def test_kubernetes_shared_worker_reuse_skips_mount_planning(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only user workers can gain a workspace while running, so other cached workers never re-plan on reuse."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    backend, _apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    backend.ensure_worker(_spec("v1:tenant-123:shared:helper"), now=10.0)
    monkeypatch.setattr(
        kubernetes_resources_module,
        "plan_scoped_workspace_mounts",
        lambda **_kwargs: pytest.fail("cached shared workers must not re-plan their mounts"),
    )

    backend.ensure_worker(_spec("v1:tenant-123:shared:helper"), now=20.0)


def test_kubernetes_backend_recreates_user_agent_deployment_when_private_visibility_changes(tmp_path: Path) -> None:
    """Changing private visibility should recreate the Deployment instead of relying on patch semantics."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    worker_key = resolve_worker_key(
        "user_agent",
        ToolExecutionIdentity(
            channel="matrix",
            agent_name="mind",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
            tenant_id="tenant-123",
        ),
        agent_name="mind",
    )

    assert worker_key is not None
    private_workspace = _materialize_private_workspace(backend.storage_root, worker_key, "@alice:example.org")

    backend.ensure_worker(_spec(worker_key, private_agent_names=frozenset()), now=10.0)
    backend.ensure_worker(_spec(worker_key, private_agent_names=frozenset({"mind"})), now=20.0)

    assert len(apps_api.created_bodies) == 2
    recreated_worker_id = apps_api.created_bodies[-1]["metadata"]["name"]
    assert apps_api.deleted_names == [recreated_worker_id]
    assert "/app/worker/agents/mind/workspace" in _storage_mounts(apps_api.created_bodies[0])
    mount_paths = {path: mount["subPath"] for path, mount in _storage_mounts(apps_api.created_bodies[-1]).items()}
    relative_workspace = private_workspace.relative_to(backend.storage_root).as_posix()

    assert mount_paths[f"/app/worker/{relative_workspace}"] == relative_workspace
    assert f"/app/worker/private_instances/{worker_dir_name(worker_key)}" not in mount_paths
    assert not any(path.startswith("/app/worker/agents/") for path in mount_paths)


def test_kubernetes_backend_waits_for_deployment_deletion_before_recreate(tmp_path: Path) -> None:
    """Template-drift replacement should wait for actual deletion instead of patching a terminating Deployment."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    worker_key = resolve_worker_key(
        "user_agent",
        ToolExecutionIdentity(
            channel="matrix",
            agent_name="mind",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
            tenant_id="tenant-123",
        ),
        agent_name="mind",
    )

    assert worker_key is not None
    private_workspace = _materialize_private_workspace(backend.storage_root, worker_key, "@alice:example.org")

    backend.ensure_worker(_spec(worker_key, private_agent_names=frozenset()), now=10.0)
    worker_id = apps_api.created_bodies[0]["metadata"]["name"]
    apps_api.delete_read_lag_by_name[worker_id] = 1

    backend.ensure_worker(_spec(worker_key, private_agent_names=frozenset({"mind"})), now=20.0)

    assert apps_api.deleted_names == [worker_id]
    assert len(apps_api.created_bodies) == 2
    relative_workspace = private_workspace.relative_to(backend.storage_root).as_posix()
    assert (
        _storage_mounts(apps_api.created_bodies[-1])[f"/app/worker/{relative_workspace}"]["subPath"]
        == relative_workspace
    )


@pytest.mark.parametrize("worker_key", ["v1:tenant-123:unscoped:general", "v1:tenant-123:user:@alice:example.org"])
def test_kubernetes_backend_mirrors_shared_credentials_for_unscoped_and_scoped_workers(
    monkeypatch: pytest.MonkeyPatch,
    worker_key: str,
) -> None:
    """Unscoped and scoped dedicated workers mirror shared UI credentials through the same allowlisted sync."""
    backend, _apps_api, _core_api = _backend()
    sync_calls: list[tuple[str, frozenset[str] | None]] = []

    def _record_sync(
        worker_key: str,
        *,
        allowed_services: frozenset[str] | None = None,
        credentials_manager: object | None = None,
    ) -> None:
        del credentials_manager
        sync_calls.append((worker_key, allowed_services))

    monkeypatch.setattr(
        "mindroom.workers.backends.kubernetes.sync_shared_credentials_to_worker",
        _record_sync,
    )

    backend.ensure_worker(_spec(worker_key), now=10.0)

    assert sync_calls == [(worker_key, DEFAULT_WORKER_GRANTABLE_CREDENTIALS)]


def test_kubernetes_backend_uses_configured_worker_grantable_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dedicated workers should use the config-authored worker credential allowlist."""
    backend, _apps_api, _core_api = _backend(
        worker_grantable_credentials=frozenset({"openai", "github_private"}),
    )
    sync_calls: list[frozenset[str] | None] = []

    def _record_sync(
        worker_key: str,
        *,
        allowed_services: frozenset[str] | None = None,
        credentials_manager: object | None = None,
    ) -> None:
        del worker_key, credentials_manager
        sync_calls.append(allowed_services)

    monkeypatch.setattr(
        "mindroom.workers.backends.kubernetes.sync_shared_credentials_to_worker",
        _record_sync,
    )

    backend.ensure_worker(_spec("v1:tenant-123:user:@alice:example.org"), now=10.0)
    backend.ensure_worker(_spec("v1:tenant-123:user:@alice:example.org"), now=20.0)

    assert _launch_of(backend).grantable_credentials == frozenset({"openai", "github_private"})
    assert sync_calls == [frozenset({"openai", "github_private"})] * 2


def test_kubernetes_backend_uses_empty_worker_grantable_credentials_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dedicated workers should pass through an explicit deny-all worker credential allowlist."""
    backend, _apps_api, _core_api = _backend(worker_grantable_credentials=frozenset())
    sync_calls: list[frozenset[str] | None] = []

    def _record_sync(
        worker_key: str,
        *,
        allowed_services: frozenset[str] | None = None,
        credentials_manager: object | None = None,
    ) -> None:
        del worker_key, credentials_manager
        sync_calls.append(allowed_services)

    monkeypatch.setattr(
        "mindroom.workers.backends.kubernetes.sync_shared_credentials_to_worker",
        _record_sync,
    )

    backend.ensure_worker(_spec("v1:tenant-123:user:@alice:example.org"), now=10.0)

    assert sync_calls == [frozenset()]


def test_kubernetes_script_worker_profile_mirrors_no_global_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A script-specific Kubernetes worker denies automatic credential mirroring."""
    backend, _apps_api, _core_api = _backend(
        worker_grantable_credentials=frozenset({"openai", "github_private"}),
    )
    sync_calls: list[frozenset[str] | None] = []

    def _record_sync(
        worker_key: str,
        *,
        allowed_services: frozenset[str] | None = None,
        credentials_manager: object | None = None,
    ) -> None:
        del worker_key, credentials_manager
        sync_calls.append(allowed_services)

    monkeypatch.setattr(
        "mindroom.workers.backends.kubernetes.sync_shared_credentials_to_worker",
        _record_sync,
    )

    backend.ensure_worker(
        _spec(
            "v1:tenant-123:user:@alice:example.org",
            mirror_grantable_credentials=False,
        ),
        now=10.0,
    )
    backend.ensure_worker(
        _spec(
            "v1:tenant-123:user:@alice:example.org",
            mirror_grantable_credentials=False,
        ),
        now=20.0,
    )

    assert sync_calls == [frozenset()] * 2


@pytest.mark.parametrize("auxiliary_scratch", [False, True], ids=["exclusive-scratch", "auxiliary-scratch"])
def test_auxiliary_manager_retires_legacy_mounts_and_bounds_inventory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    auxiliary_scratch: bool,
) -> None:
    """Only auxiliary manager construction fences legacy mounts and sets an inventory timeout."""
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "data",
        process_env={
            "MINDROOM_WORKER_BACKEND": "docker" if auxiliary_scratch else "kubernetes",
            "MINDROOM_KUBERNETES_WORKER_IMAGE": "test-image",
            "MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "https://{worker}.scratch.example.org",
            "KUBECONFIG": str(tmp_path / "unused-kubeconfig"),
        },
    )
    retire = MagicMock()
    monkeypatch.setattr(legacy_state_root_mounts, "retire_kubernetes_state_root_worker_mounts", retire)
    configured = configure_kubernetes_worker_backend(
        paths,
        auth_token=_TEST_AUTH_TOKEN,
        storage_root=paths.storage_root,
        auxiliary_scratch=auxiliary_scratch,
    )
    retire.assert_not_called()
    backend = configured.build(lambda: _launch(paths))
    assert isinstance(backend, _KubernetesWorkerBackend)
    if auxiliary_scratch:
        retire.assert_called_once_with(backend._resources)
    else:
        retire.assert_not_called()
    apps_api = _FakeAppsApi()
    _wire_fake_apis(backend, apps_api, _FakeCoreApi())

    with patch.object(apps_api, "list_namespaced_deployment", wraps=apps_api.list_namespaced_deployment) as inventory:
        backend.maintain_workers()

    inventory.assert_called_once()
    assert inventory.call_args.kwargs["_request_timeout"] == (5.0 if auxiliary_scratch else None)


def test_kubernetes_backend_cleanup_scales_idle_workers_to_zero() -> None:
    """Idle cleanup should scale dedicated workers to zero while keeping their metadata."""
    backend, apps_api, core_api = _backend(idle_timeout_seconds=5.0)
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    deployment = apps_api.deployments[handle.worker_id]
    deployment.metadata.annotations["mindroom.ai/last-used-at"] = "0.0"
    deployment.metadata.annotations["mindroom.ai/worker-status"] = "ready"

    cleaned = backend.cleanup_idle_workers(now=10.0)

    assert len(cleaned) == 1
    assert cleaned[0].worker_key == _TEST_SCOPED_WORKER_KEY_A
    assert cleaned[0].status == "idle"
    assert deployment.spec.replicas == 0
    assert apps_api.deployments[handle.worker_id].metadata.annotations["mindroom.ai/worker-status"] == "idle"
    assert handle.worker_id not in core_api.services
    assert handle.worker_id not in core_api.secrets


@pytest.mark.parametrize("stored_status", ["ready", "starting", "failed"])
def test_kubernetes_backend_unready_workers_respect_idle_expiry(stored_status: str) -> None:
    """Only previously ready workers expire after losing pod readiness."""
    backend, apps_api, core_api = _backend(idle_timeout_seconds=5.0)
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    deployment = apps_api.deployments[handle.worker_id]
    deployment.status.ready_replicas = 0
    deployment.metadata.annotations["mindroom.ai/worker-status"] = stored_status

    assert backend.cleanup_idle_workers(now=4.0) == []
    assert deployment.spec.replicas == 1
    cleaned = backend.cleanup_idle_workers(now=10.0)

    if stored_status == "ready":
        assert [worker.worker_id for worker in cleaned] == [handle.worker_id]
        assert deployment.spec.replicas == 0
        assert handle.worker_id not in core_api.services
        assert handle.worker_id not in core_api.secrets
    else:
        assert cleaned == []
        assert deployment.spec.replicas == 1
        assert handle.worker_id in core_api.services
        assert handle.worker_id in core_api.secrets


def _expire(apps_api: _FakeAppsApi, worker_id: str, *, replicas: int) -> None:
    deployment = apps_api.deployments[worker_id]
    deployment.metadata.annotations["mindroom.ai/last-used-at"] = "0.0"
    deployment.metadata.annotations["mindroom.ai/worker-status"] = "ready" if replicas else "idle"
    deployment.spec.replicas = replicas


def test_kubernetes_cleanup_caps_only_subagent_worker_idle_timeout(tmp_path: Path) -> None:
    """With a 24-hour general timeout, only the subagent worker expires after 30 minutes."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths, idle_timeout_seconds=24 * 60 * 60)
    base_key = _TEST_SCOPED_WORKER_KEY_A
    subagent_key = subagent_worker_key(base_key, "d" * 32)
    thread_key = thread_worker_key(base_key, "!room:example.test", "$thread")
    handles = {
        key: backend.ensure_worker(_spec(key, state_scope_worker_key=None if key == base_key else base_key), now=0.0)
        for key in (base_key, subagent_key, thread_key)
    }

    assert backend.cleanup_idle_workers(now=29 * 60) == []
    assert [worker.worker_key for worker in backend.cleanup_idle_workers(now=31 * 60)] == [subagent_key]
    subagent_id = handles[subagent_key].worker_id
    assert apps_api.deployments[subagent_id].spec.replicas == 0
    assert [worker.worker_key for worker in backend.cleanup_idle_workers(now=31 * 60 + 1)] == [subagent_key]
    assert subagent_id not in apps_api.deployments
    assert (backend.storage_root / backend._state_subpath(subagent_key)).exists() is False
    assert all(apps_api.deployments[handles[key].worker_id].spec.replicas == 1 for key in (base_key, thread_key))


_PINNED_OWN_WORKERS = pytest.mark.parametrize(
    "pin",
    [
        lambda key: subagent_worker_key(key, "d" * 32),
        lambda key: thread_worker_key(key, "!room:example.test", "$thread"),
    ],
    ids=["subagent", "thread"],
)


@_PINNED_OWN_WORKERS
@pytest.mark.parametrize("replicas", [1, 0], ids=["running", "scaled-down"])
def test_kubernetes_cleanup_removes_an_expired_subagent_worker(
    tmp_path: Path,
    replicas: int,
    pin: Callable[[str], str],
) -> None:
    """An expired subagent's or thread's own worker is removed with its state; normal and script workers stay."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths, idle_timeout_seconds=5.0)
    base_key = "v1:test:user_agent:@alice:example.test:watcher"
    script_key = script_worker_key_for_run(base_key, f"script-{'c' * 32}")
    subagent_key = pin(base_key)
    handles = {
        key: backend.ensure_worker(
            _spec(key, private_agent_names=frozenset(), state_scope_worker_key=None if key == base_key else base_key),
            now=0.0,
        )
        for key in (base_key, script_key, subagent_key)
    }
    for key, handle in handles.items():
        _expire(apps_api, handle.worker_id, replicas=replicas if key == subagent_key else 1)
    subagent_root = backend.storage_root / backend._state_subpath(subagent_key)

    subagent_id = handles[subagent_key].worker_id
    cleaned = backend.cleanup_idle_workers(now=10.0)
    if replicas:
        # A running one is scaled down like any idle worker first, and removed on the next pass.
        assert {handle.worker_key for handle in cleaned} == {base_key, script_key, subagent_key}
        assert apps_api.deployments[subagent_id].spec.replicas == 0
        assert subagent_root.is_dir()
        cleaned = backend.cleanup_idle_workers(now=11.0)
        assert {handle.worker_key for handle in cleaned} == {subagent_key}
    else:
        assert {handle.worker_key for handle in cleaned} == {base_key, script_key, subagent_key}

    assert subagent_id not in apps_api.deployments
    assert subagent_id not in core_api.services
    assert subagent_id not in core_api.secrets
    assert subagent_root.exists() is False
    for key in (base_key, script_key):
        assert apps_api.deployments[handles[key].worker_id].spec.replicas == 0
        assert (backend.storage_root / backend._state_subpath(key)).is_dir()


def test_kubernetes_cleanup_goes_on_when_a_subagent_worker_cannot_be_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A subagent worker whose removal fails stays for the next pass, and the pass still scales other workers down."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths, idle_timeout_seconds=5.0)
    subagent_key = subagent_worker_key(_TEST_SCOPED_WORKER_KEY_A, "d" * 32)
    subagent = backend.ensure_worker(_spec(subagent_key, state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    normal = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_B), now=0.0)
    _expire(apps_api, subagent.worker_id, replicas=0)
    _expire(apps_api, normal.worker_id, replicas=1)

    def fail(worker_key: str) -> None:
        msg = f"cannot remove {worker_key}"
        raise WorkerBackendError(msg)

    monkeypatch.setattr(backend, "_retire_worker_locked", fail)
    with capture_logs() as logs:
        cleaned = backend.cleanup_idle_workers(now=10.0)

    assert [handle.worker_key for handle in cleaned] == [_TEST_SCOPED_WORKER_KEY_B]
    assert apps_api.deployments[normal.worker_id].spec.replicas == 0
    assert subagent.worker_id in apps_api.deployments
    assert [entry["worker"] for entry in logs if entry["event"] == "pinned_worker_retire_failed"] == [
        worker_log_id(subagent_key),
    ]


def test_kubernetes_cleanup_retries_a_subagent_worker_whose_removal_failed_midway(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A removal the cluster refuses midway keeps the Deployment, the pass goes on, and the next pass removes the rest."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths, idle_timeout_seconds=5.0)
    subagent_key = subagent_worker_key(_TEST_SCOPED_WORKER_KEY_A, "d" * 32)
    subagent = backend.ensure_worker(_spec(subagent_key, state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    _expire(apps_api, subagent.worker_id, replicas=0)
    subagent_root = backend.storage_root / backend._state_subpath(subagent_key)
    normal = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_B), now=0.0)
    _expire(apps_api, normal.worker_id, replicas=1)
    delete_secret = backend._resources.delete_secret

    def unavailable_once(secret_name: str) -> None:
        # The cluster answers 503 once, as an API server under load does, after the Service is already gone.
        monkeypatch.setattr(backend._resources, "delete_secret", delete_secret)
        del secret_name
        raise _FakeApiError(503)

    monkeypatch.setattr(backend._resources, "delete_secret", unavailable_once)

    assert [handle.worker_key for handle in backend.cleanup_idle_workers(now=10.0)] == [_TEST_SCOPED_WORKER_KEY_B]
    assert apps_api.deployments[normal.worker_id].spec.replicas == 0
    assert subagent.worker_id in apps_api.deployments
    assert subagent_root.is_dir()

    assert [handle.worker_key for handle in backend.cleanup_idle_workers(now=11.0)] == [subagent_key]
    assert subagent.worker_id not in apps_api.deployments
    assert subagent_root.exists() is False


def test_kubernetes_cleanup_stops_then_removes_a_failed_subagent_worker(tmp_path: Path) -> None:
    """A subagent worker whose start failed is stopped once expired and removed on the next pass."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths, idle_timeout_seconds=5.0)
    subagent_key = subagent_worker_key(_TEST_SCOPED_WORKER_KEY_A, "d" * 32)
    subagent = backend.ensure_worker(_spec(subagent_key, state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    deployment = apps_api.deployments[subagent.worker_id]
    deployment.metadata.annotations["mindroom.ai/last-used-at"] = "0.0"
    deployment.metadata.annotations["mindroom.ai/worker-status"] = "failed"

    assert [handle.worker_key for handle in backend.cleanup_idle_workers(now=10.0)] == [subagent_key]
    assert apps_api.deployments[subagent.worker_id].spec.replicas == 0
    assert [handle.worker_key for handle in backend.cleanup_idle_workers(now=11.0)] == [subagent_key]
    assert subagent.worker_id not in apps_api.deployments


def test_kubernetes_cleanup_removes_a_subagent_worker_with_read_only_directories(tmp_path: Path) -> None:
    """Read-only directories a tool left in a worker's files, such as Go's module cache, do not block its removal."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths, idle_timeout_seconds=5.0)
    subagent_key = subagent_worker_key(_TEST_SCOPED_WORKER_KEY_A, "d" * 32)
    subagent = backend.ensure_worker(_spec(subagent_key, state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    _expire(apps_api, subagent.worker_id, replicas=0)
    locked = backend.storage_root / backend._state_subpath(subagent_key) / "cache" / "readonly"
    locked.mkdir(parents=True)
    (locked / "module.go").write_text("package m\n", encoding="utf-8")
    locked.chmod(0o555)
    subagent_root = backend.storage_root / backend._state_subpath(subagent_key)
    try:
        assert [handle.worker_key for handle in backend.cleanup_idle_workers(now=10.0)] == [subagent_key]
    finally:
        if locked.exists():
            locked.chmod(0o755)

    assert subagent.worker_id not in apps_api.deployments
    assert subagent_root.exists() is False


@_PINNED_OWN_WORKERS
def test_kubernetes_cleanup_keeps_a_subagent_worker_inside_the_idle_timeout(
    tmp_path: Path,
    pin: Callable[[str], str],
) -> None:
    """A subagent's or thread's own worker used within the idle timeout keeps running."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths, idle_timeout_seconds=5.0)
    subagent_key = pin(_TEST_SCOPED_WORKER_KEY_A)
    handle = backend.ensure_worker(_spec(subagent_key, state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A), now=6.0)

    assert backend.cleanup_idle_workers(now=10.0) == []
    assert apps_api.deployments[handle.worker_id].spec.replicas == 1


def _named_backend(
    tmp_path: Path,
    *,
    process_started_at: float = 0.0,
    **settings: float,
) -> tuple[_KubernetesWorkerBackend, _FakeAppsApi, _FakeCoreApi]:
    """Return a backend, storing below ``tmp_path``, whose named workers expire as ``settings`` say.

    Its process counts as started at ``process_started_at``, so the workers a test starts at small timestamps are its
    own; a later backend on the same path is the next process.
    """
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths, idle_timeout_seconds=1800.0, **settings)
    backend._process_started_at = process_started_at
    return backend, apps_api, core_api


def _named_spec(name_digit: str = "e") -> WorkerSpec:
    return _spec(
        named_worker_key(_TEST_SCOPED_WORKER_KEY_A, name_digit * 32),
        state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A,
    )


def test_kubernetes_broken_answer_still_stops_a_named_worker(tmp_path: Path) -> None:
    """A named worker must not silently resume on a replacement pod."""
    backend, apps_api, _core_api = _named_backend(tmp_path)
    handle = backend.ensure_worker(_named_spec(), now=10.0)

    result = backend.record_failure(handle.worker_key, "answer broke off", now=11.0, stop=False)

    assert result.status == "failed"
    assert apps_api.deployments[handle.worker_id].spec.replicas == 0


def test_kubernetes_cleanup_stops_then_removes_a_named_worker_no_call_ran_in(tmp_path: Path) -> None:
    """A named worker idle past its own, shorter timeout is stopped and then removed with its state."""
    backend, apps_api, core_api = _named_backend(tmp_path, named_worker_idle_timeout_seconds=5.0)
    named = backend.ensure_worker(_named_spec(), now=0.0)
    normal = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    named_root = backend.storage_root / backend._state_subpath(named.worker_key)

    assert backend.cleanup_idle_workers(now=4.0) == []
    # A call in flight keeps its worker in use, which the cleanup loop records before every pass.
    backend.touch_worker(named.worker_key, now=4.0)
    assert backend.cleanup_idle_workers(now=8.0) == []

    assert [handle.worker_key for handle in backend.cleanup_idle_workers(now=9.0)] == [named.worker_key]
    assert apps_api.deployments[named.worker_id].spec.replicas == 0
    assert named_root.is_dir()
    assert [handle.worker_key for handle in backend.cleanup_idle_workers(now=10.0)] == [named.worker_key]

    assert named.worker_id not in apps_api.deployments
    assert named.worker_id not in core_api.services
    assert named.worker_id not in core_api.secrets
    assert named_root.exists() is False
    # The agent's normal worker follows the ordinary idle timeout.
    assert apps_api.deployments[normal.worker_id].spec.replicas == 1


def test_kubernetes_cleanup_stops_a_named_worker_at_its_maximum_age_whatever_runs_in_it(tmp_path: Path) -> None:
    """A named worker that reaches its maximum age is stopped even while calls keep it in use."""
    backend, apps_api, _core_api = _named_backend(tmp_path, named_worker_max_age_seconds=100.0)
    named = backend.ensure_worker(_named_spec(), now=0.0)

    backend.touch_worker(named.worker_key, now=99.0)
    assert backend.cleanup_idle_workers(now=99.0) == []
    backend.touch_worker(named.worker_key, now=100.0)

    assert [handle.worker_key for handle in backend.cleanup_idle_workers(now=100.0)] == [named.worker_key]
    assert apps_api.deployments[named.worker_id].spec.replicas == 0
    assert [handle.worker_key for handle in backend.cleanup_idle_workers(now=101.0)] == [named.worker_key]
    assert named.worker_id not in apps_api.deployments


def test_kubernetes_cleanup_removes_a_stopped_named_worker_before_it_expires(tmp_path: Path) -> None:
    """A named worker that failed is removed on the next pass, because its reply starts a new one instead."""
    backend, apps_api, core_api = _named_backend(tmp_path)
    named = backend.ensure_worker(_named_spec(), now=0.0)
    subagent_key = subagent_worker_key(_TEST_SCOPED_WORKER_KEY_A, "d" * 32)
    subagent = backend.ensure_worker(_spec(subagent_key, state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    backend.record_failure(named.worker_key, "pod was evicted", now=1.0)
    backend.record_failure(subagent.worker_key, "pod was evicted", now=1.0)

    assert [handle.worker_key for handle in backend.cleanup_idle_workers(now=2.0)] == [named.worker_key]

    assert named.worker_id not in apps_api.deployments
    assert named.worker_id not in core_api.services
    assert (backend.storage_root / backend._state_subpath(named.worker_key)).exists() is False
    # A subagent's worker stays until the idle timeout, as a follow-up may restart it.
    assert subagent.worker_id in apps_api.deployments


def test_a_failure_from_a_replaced_named_worker_does_not_stop_its_replacement(tmp_path: Path) -> None:
    """A call that fails late on a pod the worker has since replaced leaves the replacement running."""
    backend, apps_api, _core_api = _named_backend(tmp_path)
    spec = _named_spec()
    replaced = backend.ensure_worker(spec, now=0.0)
    # Two calls ran on the pod when it died: the first to fail stops the worker.
    record_proxy_response_failure_for_worker(
        worker_handle=replaced,
        worker_manager=backend,
        error="connection reset",
        failure_kind=None,
    )
    replacement = backend.ensure_worker(spec, now=10.0)
    # The replacement is a new worker, whose starts count from one again.
    assert (replacement.startup_count, replacement.worker_id) == (replaced.startup_count, replaced.worker_id)

    record_proxy_response_failure_for_worker(
        worker_handle=replaced,
        worker_manager=backend,
        error="connection reset",
        failure_kind=None,
    )

    assert apps_api.deployments[replacement.worker_id].spec.replicas == 1
    # A call that reaches the replacement through the ready cache fails it like any other.
    cached = backend.ensure_worker(spec, now=11.0)
    record_proxy_response_failure_for_worker(
        worker_handle=cached,
        worker_manager=backend,
        error="connection reset",
        failure_kind=None,
    )
    assert apps_api.deployments[replacement.worker_id].spec.replicas == 0


def test_kubernetes_backend_replaces_a_stopped_named_worker_instead_of_restarting_it(tmp_path: Path) -> None:
    """The next start of a stopped named worker is an empty one with its full lifetime; a subagent's worker restarts."""
    backend, _apps_api, _core_api = _named_backend(tmp_path)
    subagent_key = subagent_worker_key(_TEST_SCOPED_WORKER_KEY_A, "d" * 32)
    specs = {
        "named": _named_spec(),
        "subagent": _spec(subagent_key, state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A),
    }
    leftovers = {}
    for kind, spec in specs.items():
        backend.ensure_worker(spec, now=0.0)
        leftovers[kind] = backend.storage_root / backend._state_subpath(spec.worker_key) / "cache" / "left-behind"
        leftovers[kind].parent.mkdir(parents=True, exist_ok=True)
        leftovers[kind].write_text("from the first start", encoding="utf-8")
        backend.record_failure(spec.worker_key, "pod was evicted", now=5.0)

    restarted = {kind: backend.ensure_worker(spec, now=100.0) for kind, spec in specs.items()}

    assert {handle.status for handle in restarted.values()} == {"ready"}
    assert (restarted["named"].created_at, restarted["named"].startup_count) == (100.0, 1)
    assert leftovers["named"].exists() is False
    assert (restarted["subagent"].created_at, restarted["subagent"].startup_count) == (0.0, 2)
    assert leftovers["subagent"].is_file()


@pytest.mark.parametrize("pin", [subagent_worker_key, named_worker_key], ids=["subagent", "named"])
def test_kubernetes_maintenance_removes_the_files_a_failed_removal_left_behind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pin: Callable[[str, str], str],
) -> None:
    """A removal that fails after its Deployment is gone is retried from the worker's files once they stay orphaned."""
    backend, apps_api, core_api = _named_backend(tmp_path, named_worker_idle_timeout_seconds=5.0)
    backend.idle_timeout_seconds = 5.0
    pinned = backend.ensure_worker(
        _spec(pin(_TEST_SCOPED_WORKER_KEY_A, "d" * 32), state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A),
        now=0.0,
    )
    _expire(apps_api, pinned.worker_id, replicas=0)
    pinned_root = backend.storage_root / backend._state_subpath(pinned.worker_key)

    def stale_file_handle(*_args: object) -> None:
        msg = "stale file handle"
        raise OSError(msg)

    with monkeypatch.context() as failing, capture_logs() as logs:
        failing.setattr(worker_retirement_module, "_remove_tree", stale_file_handle)
        assert backend.maintain_workers(now=10.0).cleaned == ()
    assert [entry["worker"] for entry in logs if entry["event"] == "pinned_worker_retire_failed"] == [
        worker_log_id(pinned.worker_key),
    ]
    # The Deployment, the Service, and the Secret are gone, so only the files stay, which no Deployment names.
    assert pinned.worker_id not in apps_api.deployments
    assert pinned.worker_id not in core_api.services
    assert pinned_root.is_dir()

    # Files without a Deployment are left alone until they have stayed that way for the grace period.
    grace = kubernetes_backend_module._ORPHANED_STATE_GRACE_SECONDS
    backend.maintain_workers(now=11.0)
    backend.maintain_workers(now=10.0 + grace)
    assert pinned_root.is_dir()

    backend.maintain_workers(now=11.0 + grace)

    assert pinned_root.exists() is False


@pytest.mark.parametrize(
    ("failure_errno", "matching_marker"),
    [(errno.ENOSPC, False), (errno.EDQUOT, False), (errno.EIO, True)],
    ids=["full", "quota", "reuse"],
)
def test_kubernetes_retirement_can_free_space_when_a_marker_cannot_be_allocated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure_errno: int,
    matching_marker: bool,
) -> None:
    """A full volume cannot trap the subagent's removable cache, even with named workers disabled."""
    backend, apps, _core = _named_backend(tmp_path)
    backend.named_workers_max = 0
    key = subagent_worker_key(_TEST_SCOPED_WORKER_KEY_A, "d" * 32)
    worker = backend.ensure_worker(_spec(key, state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    root = backend.storage_root / backend._state_subpath(key)
    (root / "cache").write_text("discard", encoding="utf-8")
    marker = root.with_name(f"{root.name}.retiring")
    if matching_marker:
        marker.write_text(key, encoding="utf-8")
    open_at = os.open

    def fail_marker_creation(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        if flags & os.O_CREAT and os.fsdecode(path).startswith(".retiring-"):
            assert worker.worker_id not in apps.deployments
            raise OSError(failure_errno, os.strerror(failure_errno))
        return open_at(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", fail_marker_creation)
    backend.retire_worker(key)

    assert worker.worker_id not in apps.deployments
    assert not root.exists()
    assert not marker.exists()
    assert caplog.messages.count("worker_retirement_marker_allocation_failed") == int(not matching_marker)


@pytest.mark.parametrize("blocker", ["running", "terminating", "replica_set", "lookup_fails"])
def test_kubernetes_orphan_sweep_waits_until_worker_dependents_are_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    blocker: str,
) -> None:
    """Deleting a Deployment externally does not make the worker's state safe to remove."""
    backend, apps_api, core_api = _named_backend(tmp_path)
    worker_key = subagent_worker_key(_TEST_SCOPED_WORKER_KEY_A, "d" * 32)
    worker = backend.ensure_worker(_spec(worker_key, state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    worker_id = worker.worker_id
    state = backend.storage_root / backend._state_subpath(worker_key)
    labels = apps_api.deployments.pop(worker_id).metadata.labels
    core_api.pods["terminal"] = _to_namespace({"metadata": {"labels": labels}, "status": {"phase": "Succeeded"}})
    core_api.pods["other"] = _to_namespace(
        {"metadata": {"labels": {**labels, "mindroom.ai/worker-id": "other"}}, "status": {"phase": "Running"}},
    )

    def denied(*_args: object, **_kwargs: object) -> None:
        raise _FakeApiError(403)

    now = 1.0 + kubernetes_backend_module._ORPHANED_STATE_GRACE_SECONDS
    backend.maintain_workers(now=1.0)
    with monkeypatch.context() as patch:
        if blocker == "lookup_fails":
            patch.setattr(core_api, "list_namespaced_pod", denied)
        elif blocker == "replica_set":
            patch.setitem(apps_api.replica_sets, "dependent", _to_namespace({"metadata": {"labels": labels}}))
        else:
            metadata = {"labels": labels}
            if blocker == "terminating":
                metadata["deletionTimestamp"] = "2026-01-01T00:00:00Z"
            pod = _to_namespace({"metadata": metadata, "status": {"phase": "Running"}})
            patch.setitem(core_api.pods, "dependent", pod)
        backend.maintain_workers(now=now)
        assert state.is_dir()
        assert worker_id in core_api.services
        assert worker_id in core_api.secrets

    backend.maintain_workers(now=now + 1)
    assert not state.exists()
    assert worker_id not in core_api.services
    assert worker_id not in core_api.secrets


def _remove_only_the_manifest(state_root: Path) -> Callable[..., None]:
    """Return a tree removal that deletes the worker's startup manifest and then fails, as a removal cut short does."""

    def remove(*_args: object) -> None:
        (state_root / ".runtime" / "startup_manifest.json").unlink()
        msg = "stale file handle"
        raise OSError(msg)

    return remove


@pytest.mark.parametrize("pin", [subagent_worker_key, named_worker_key], ids=["subagent", "named"])
def test_kubernetes_maintenance_finishes_a_removal_that_was_cut_short_before_a_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pin: Callable[[str, str], str],
) -> None:
    """Files a removal left without their manifest are still removed, also by the process that starts next."""
    backend, apps_api, _core_api = _named_backend(tmp_path, named_worker_idle_timeout_seconds=5.0)
    backend.idle_timeout_seconds = 5.0
    pinned = backend.ensure_worker(
        _spec(pin(_TEST_SCOPED_WORKER_KEY_A, "d" * 32), state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A),
        now=0.0,
    )
    _expire(apps_api, pinned.worker_id, replicas=0)
    pinned_root = backend.storage_root / backend._state_subpath(pinned.worker_key)
    (pinned_root / "cache").mkdir(exist_ok=True)
    (pinned_root / "cache" / "wheel").write_text("left behind", encoding="utf-8")

    with monkeypatch.context() as failing:
        failing.setattr(worker_retirement_module, "_remove_tree", _remove_only_the_manifest(pinned_root))
        backend.maintain_workers(now=10.0)
    assert pinned.worker_id not in apps_api.deployments
    assert (pinned_root / "cache" / "wheel").is_file()
    assert not (pinned_root / ".runtime" / "startup_manifest.json").exists()

    # The next process knows nothing of the removal but what is on disk.
    grace = kubernetes_backend_module._ORPHANED_STATE_GRACE_SECONDS
    restarted, _apps_api, _core_api = _named_backend(tmp_path)
    restarted.maintain_workers(now=20.0)
    assert pinned_root.is_dir()
    restarted.maintain_workers(now=20.0 + grace)

    assert pinned_root.exists() is False
    assert [path.name for path in pinned_root.parent.iterdir()] == []


def test_kubernetes_backend_retires_a_worker_again_after_a_removal_that_was_cut_short(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A script run that retires its worker again, after a removal that deleted only some files, finishes it."""
    backend, apps_api, _core_api = _named_backend(tmp_path)
    base_key = "v1:test:user_agent:@alice:example.test:watcher"
    script_key = script_worker_key_for_run(base_key, f"script-{'c' * 32}")
    script = backend.ensure_worker(
        _spec(script_key, private_agent_names=frozenset(), state_scope_worker_key=base_key),
        now=0.0,
    )
    script_root = backend.storage_root / backend._state_subpath(script_key)

    with monkeypatch.context() as failing:
        failing.setattr(worker_retirement_module, "_remove_tree", _remove_only_the_manifest(script_root))
        with pytest.raises(WorkerBackendError, match="stale file handle"):
            backend.retire_worker(script_key)
    assert script.worker_id not in apps_api.deployments
    assert script_root.is_dir()

    backend.retire_worker(script_key)

    assert script_root.exists() is False
    assert [path.name for path in script_root.parent.iterdir()] == []


def test_kubernetes_maintenance_drops_the_marker_of_a_removal_that_finished(tmp_path: Path) -> None:
    """A marker whose directory is gone, as when the process died right after removing it, is removed too."""
    backend, _apps_api, _core_api = _named_backend(tmp_path)
    named = backend.ensure_worker(_named_spec(), now=0.0)
    named_root = backend.storage_root / backend._state_subpath(named.worker_key)
    finished = named_root.with_name("gone-worker.retiring")
    finished.write_text("v1:tenant-123:shared:gone", encoding="utf-8")
    # A marker that names another worker than its directory's never removes that directory.
    named_root.with_name(f"{named_root.name}.retiring").write_text(_TEST_SCOPED_WORKER_KEY_B, encoding="utf-8")
    del _apps_api.deployments[named.worker_id]

    backend.maintain_workers(now=1.0)
    backend.maintain_workers(now=1.0 + kubernetes_backend_module._ORPHANED_STATE_GRACE_SECONDS)

    assert not finished.exists()
    assert named_root.is_dir()


def test_kubernetes_orphan_sweep_keeps_its_snapshot_during_an_overlapping_sweep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A newer Deployment snapshot may drop names the first sweep is still visiting."""
    backend, apps, _core = _named_backend(tmp_path)
    for pin in ("a", "b"):
        backend.ensure_worker(_named_spec(pin), now=0.0)
    backend._retire_orphaned_pinned_workers([], now=1.0)
    visited: list[str] = []
    read_identity = backend._left_behind_worker_key
    now = 1.0 + kubernetes_backend_module._ORPHANED_STATE_GRACE_SECONDS

    def interleave(prefix: tuple[str, ...], name: str) -> str | None:
        visited.append(name)
        if len(visited) == 1:
            # A second caller lists both Deployments while the first still uses the stale inventory.
            backend._retire_orphaned_pinned_workers(list(apps.deployments.values()), now=now)
        return read_identity(prefix, name)

    monkeypatch.setattr(backend, "_left_behind_worker_key", interleave)
    backend._retire_orphaned_pinned_workers([], now=now)

    assert len(visited) == 2
    assert len(apps.deployments) == 2


def test_kubernetes_maintenance_reads_an_unreadable_manifest_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Files whose manifest could not be read, as on a storage error, are looked at again instead of kept forever."""
    backend, apps_api, _core_api = _named_backend(tmp_path)
    grace = kubernetes_backend_module._ORPHANED_STATE_GRACE_SECONDS
    named = backend.ensure_worker(_named_spec(), now=0.0)
    named_root = backend.storage_root / backend._state_subpath(named.worker_key)
    del apps_api.deployments[named.worker_id]
    backend.maintain_workers(now=1.0)

    def unreadable(*_args: object, **_kwargs: object) -> object:
        msg = "input/output error"
        raise OSError(msg)

    with monkeypatch.context() as failing:
        failing.setattr(kubernetes_backend_module, "read_worker_identity", unreadable)
        backend.maintain_workers(now=1.0 + grace)
    assert named_root.is_dir()

    # It is read again once it has stayed without a Deployment for another grace period.
    backend.maintain_workers(now=2.0 + grace)
    assert named_root.is_dir()
    backend.maintain_workers(now=1.0 + 2 * grace)

    assert named_root.exists() is False


def test_kubernetes_retirement_refuses_a_symbolic_link_marker(tmp_path: Path) -> None:
    """Retirement refuses a linked marker before changing a Deployment or any files."""
    backend, apps, _core = _named_backend(tmp_path)
    worker = backend.ensure_worker(_named_spec(), now=0.0)
    root = backend.storage_root / backend._state_subpath(worker.worker_key)
    outside = tmp_path / "not-worker-state.txt"
    outside.write_text("keep", encoding="utf-8")
    marker = root.with_name(f"{root.name}.retiring")
    marker.symlink_to(outside)

    with pytest.raises(WorkerBackendError, match="Failed to retire"):
        backend.retire_worker(worker.worker_key)

    assert outside.read_text(encoding="utf-8") == "keep"
    assert marker.is_symlink()
    assert root.is_dir()
    assert worker.worker_id in apps.deployments


def test_kubernetes_maintenance_keeps_a_script_worker_with_an_interrupted_retirement(tmp_path: Path) -> None:
    """Only explicit script retirement may resume its marker."""
    backend, apps, _core = _named_backend(tmp_path)
    normal_key = "v1:test:user_agent:@alice:example.test:watcher"
    key = script_worker_key_for_run(normal_key, f"script-{'c' * 32}")
    worker = backend.ensure_worker(
        _spec(key, state_scope_worker_key=normal_key, private_agent_names=frozenset()),
        now=0.0,
    )
    root = backend.storage_root / backend._state_subpath(key)
    root.with_name(f"{root.name}.retiring").write_text(key, encoding="utf-8")
    (root / ".runtime" / "startup_manifest.json").unlink()
    del apps.deployments[worker.worker_id]

    backend.maintain_workers(now=1.0)
    backend.maintain_workers(now=1.0 + kubernetes_backend_module._ORPHANED_STATE_GRACE_SECONDS)
    assert root.is_dir()
    backend.retire_worker(key)
    assert not root.exists()


def test_kubernetes_maintenance_removes_pinned_state_after_a_failed_auth_secret(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An early failed start leaves an ownership record even before it creates cluster resources."""
    backend, apps, _core = _named_backend(tmp_path)
    spec = _named_spec()
    root = backend.storage_root / backend._state_subpath(spec.worker_key)

    def fail_secret(**_kwargs: object) -> None:
        msg = "could not create the Secret"
        raise RuntimeError(msg)

    monkeypatch.setattr(backend._resources, "apply_auth_secret", fail_secret)
    with pytest.raises(WorkerBackendError, match="could not create the Secret"):
        backend.ensure_worker(spec, now=0.0)
    assert root.is_dir()
    assert not apps.deployments
    backend.maintain_workers(now=1.0)
    backend.maintain_workers(now=1.0 + kubernetes_backend_module._ORPHANED_STATE_GRACE_SECONDS)
    assert not root.exists()


def test_first_kubernetes_subagent_creates_private_state_before_credential_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An early manifest must not create worker state with the process's usual public directory mode."""
    backend, _apps, _core = _named_backend(tmp_path)
    backend.named_workers_max = 0
    key = subagent_worker_key(_TEST_SCOPED_WORKER_KEY_A, "d" * 32)
    root = backend.storage_root / backend._state_subpath(key)
    credentials_manager = get_runtime_credentials_manager

    def check_manifest_first(paths: RuntimePaths) -> object:
        assert sandbox_startup_manifest_path(root).is_file()
        assert root.parent.stat().st_mode & 0o777 == 0o700
        assert root.stat().st_mode & 0o777 == 0o700
        return credentials_manager(paths)

    monkeypatch.setattr(kubernetes_backend_module, "get_runtime_credentials_manager", check_manifest_first)
    assert not root.parent.exists()
    previous_umask = os.umask(0o022)
    try:
        backend.ensure_worker(_spec(key, state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    finally:
        os.umask(previous_umask)


@pytest.mark.parametrize("leftovers", ["legacy-credentials", "partial-manifest", "interrupted-retirement"])
def test_kubernetes_pinned_start_recovers_without_a_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    leftovers: str,
) -> None:
    """Only an interrupted retirement discards a pinned worker's files before a replacement starts."""
    backend, apps, _core = _named_backend(tmp_path)
    spec = _spec(
        subagent_worker_key(_TEST_SCOPED_WORKER_KEY_A, "d" * 32),
        state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A,
    )
    root = backend.storage_root / backend._state_subpath(spec.worker_key)
    manifest = root / ".runtime" / "startup_manifest.json"
    if leftovers == "partial-manifest":

        def fail_once(**_kwargs: object) -> str:
            manifest.parent.mkdir(parents=True)
            msg = "No space left on device"
            raise OSError(msg)

        with monkeypatch.context() as failing:
            failing.setattr(backend._resources, "write_startup_manifest", fail_once)
            with pytest.raises(WorkerBackendError, match="No space left"):
                backend.ensure_worker(spec, now=0.0)
    elif leftovers == "interrupted-retirement":
        worker = backend.ensure_worker(spec, now=0.0)
        with monkeypatch.context() as interrupted:
            interrupted.setattr(worker_retirement_module, "_remove_tree", _remove_only_the_manifest(root))
            with pytest.raises(WorkerBackendError):
                backend.retire_worker(worker.worker_key)
    else:
        (root / ".credentials").mkdir(parents=True)

    assert not manifest.exists()
    stale = root / "old-cache"
    stale.write_text("old state", encoding="utf-8")
    handle = backend.ensure_worker(spec, now=1.0)

    assert handle.status == "ready"
    assert handle.worker_id in apps.deployments
    assert manifest.is_file()
    assert stale.exists() is (leftovers != "interrupted-retirement")
    assert not root.with_name(f"{root.name}.retiring").exists()


@pytest.mark.parametrize("change", ["stopped", "replaced"])
def test_reusing_a_named_worker_revalidates_external_deployment_changes(tmp_path: Path, change: str) -> None:
    """A cached handle is invalid after its Deployment stops or is replaced outside this manager."""
    backend, apps, _core = _named_backend(tmp_path)
    spec = _named_spec()
    first = backend.ensure_worker(spec, now=0.0)
    deployment = apps.deployments[first.worker_id]
    if change == "stopped":
        deployment.spec.replicas = 0
    else:
        deployment.metadata.uid = "replacement-uid"

    assert backend.has_named_worker(first.worker_key)  # Stopped Deployments still count for admission.
    current = backend.ensure_worker(spec, now=1.0)

    assert current.incarnation != first.incarnation
    assert apps.deployments[current.worker_id].spec.replicas == 1


def test_kubernetes_maintenance_keeps_files_that_are_not_an_orphaned_pinned_workers(tmp_path: Path) -> None:
    """Only a pinned worker's own files without a Deployment are removed; every other directory stays."""
    backend, apps_api, _core_api = _named_backend(tmp_path, named_worker_idle_timeout_seconds=10_000.0)
    grace = kubernetes_backend_module._ORPHANED_STATE_GRACE_SECONDS
    normal = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    script_key = script_worker_key_for_run(
        "v1:test:user_agent:@alice:example.test:watcher",
        f"script-{'c' * 32}",
    )
    script = backend.ensure_worker(
        _spec(
            script_key,
            private_agent_names=frozenset(),
            state_scope_worker_key="v1:test:user_agent:@alice:example.test:watcher",
        ),
        now=0.0,
    )
    running = backend.ensure_worker(_named_spec("a"), now=0.0)
    restarted = backend.ensure_worker(_named_spec("b"), now=0.0)
    restarted_deployment = apps_api.deployments[restarted.worker_id]
    workers_root = backend.storage_root / "workers"
    (workers_root / "unrelated").mkdir()
    # A normal worker and a script worker whose Deployments someone deleted keep their files.
    for handle in (normal, script, restarted):
        del apps_api.deployments[handle.worker_id]

    backend.maintain_workers(now=1.0)
    # A start since the first pass owns its files again.
    apps_api.deployments[restarted.worker_id] = restarted_deployment
    backend.maintain_workers(now=1.0 + grace)
    backend.maintain_workers(now=2.0 + 2 * grace)

    assert {path.name for path in workers_root.iterdir()} == {
        "unrelated",
        *(
            backend._state_subpath(handle.worker_key).rpartition("/")[2]
            for handle in (normal, script, running, restarted)
        ),
    }


def test_kubernetes_maintenance_does_not_remove_files_whose_worker_is_being_started(tmp_path: Path) -> None:
    """Files without a Deployment whose worker is locked, as during its start, are left for a later pass."""
    backend, apps_api, _core_api = _named_backend(tmp_path)
    grace = kubernetes_backend_module._ORPHANED_STATE_GRACE_SECONDS
    named = backend.ensure_worker(_named_spec(), now=0.0)
    named_root = backend.storage_root / backend._state_subpath(named.worker_key)
    del apps_api.deployments[named.worker_id]
    backend.maintain_workers(now=1.0)

    with backend._worker_locks.for_key(named.worker_key):
        backend.maintain_workers(now=1.0 + grace)
    assert named_root.is_dir()

    backend.maintain_workers(now=2.0 + grace)
    assert named_root.exists() is False


def test_kubernetes_backend_logs_a_named_worker_cold_start_as_named() -> None:
    """A named worker logs its start as ``named`` with its normal worker's scope and agent."""
    backend, _apps_api, _core_api = _backend()
    spec = _named_spec()

    with capture_logs() as logs:
        backend.ensure_worker(spec, now=10.0)

    [record] = _cold_start_records(logs)
    assert (record["kind"], record["scope"], record["agent_name"]) == ("named", "shared", "code")
    assert record["worker"] == worker_log_id(spec.worker_key)


def test_kubernetes_named_worker_settings_come_from_the_environment(tmp_path: Path) -> None:
    """The named worker limits default sensibly and follow their environment variables."""
    env = {
        "MINDROOM_WORKER_BACKEND": "kubernetes",
        "MINDROOM_KUBERNETES_WORKER_IMAGE": "test-image",
        "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME": "test-pvc",
    }

    def configured(extra: dict[str, str]) -> tuple[KubernetesWorkerBackendConfig, tuple[str, ...]]:
        runtime_paths = resolve_primary_runtime_paths(
            config_path=tmp_path / "config.yaml",
            storage_path=tmp_path / "storage",
            process_env={**env, **extra},
        )
        signature = configure_kubernetes_worker_backend(
            runtime_paths,
            auth_token=_TEST_AUTH_TOKEN,
            storage_root=runtime_paths.storage_root,
        ).signature
        return KubernetesWorkerBackendConfig.from_runtime(runtime_paths), signature

    defaults, default_signature = configured({})
    custom, custom_signature = configured(
        {
            "MINDROOM_KUBERNETES_NAMED_WORKER_IDLE_TIMEOUT_SECONDS": "120",
            "MINDROOM_KUBERNETES_NAMED_WORKER_MAX_AGE_SECONDS": "3600",
            "MINDROOM_KUBERNETES_NAMED_WORKERS_MAX": "4",
        },
    )

    assert (
        defaults.named_worker_idle_timeout_seconds,
        defaults.named_worker_max_age_seconds,
        defaults.named_workers_max,
    ) == (600.0, 14400.0, 16)
    assert (
        custom.named_worker_idle_timeout_seconds,
        custom.named_worker_max_age_seconds,
        custom.named_workers_max,
    ) == (120.0, 3600.0, 4)
    # The manager is rebuilt when a limit changes, and unchanged defaults keep the signature older releases built.
    assert custom_signature != default_signature
    assert not any(part.startswith("named-workers:") for part in default_signature)


@pytest.mark.parametrize("limit", [0, -1])
def test_kubernetes_named_worker_limit_can_disable_but_not_be_negative(tmp_path: Path, limit: int) -> None:
    """The deployment limit accepts zero and rejects a negative value instead of clamping either."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_KUBERNETES_WORKER_IMAGE": "test-image",
            "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME": "test-pvc",
            "MINDROOM_KUBERNETES_NAMED_WORKERS_MAX": str(limit),
        },
    )
    if limit < 0:
        with pytest.raises(WorkerBackendError, match="MINDROOM_KUBERNETES_NAMED_WORKERS_MAX"):
            KubernetesWorkerBackendConfig.from_runtime(runtime_paths)
    else:
        assert KubernetesWorkerBackendConfig.from_runtime(runtime_paths).named_workers_max == 0


def test_script_recovery_contract_ignores_named_worker_limits() -> None:
    """Changing how long named workers live or how many may run leaves a live script worker's authority unchanged."""
    backend, _apps, _core = _backend()
    initial = backend.script_recovery_signature()
    backend.config = replace(
        backend.config,
        named_worker_idle_timeout_seconds=60.0,
        named_worker_max_age_seconds=120.0,
        named_workers_max=1,
    )

    assert backend.script_recovery_signature() == initial


def test_kubernetes_backend_cleanup_skips_locked_worker() -> None:
    """Maintenance must leave an in-flight ensure alone and continue other cleanup."""
    backend, apps_api, _core_api = _backend(idle_timeout_seconds=5.0)
    held = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    free = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_B), now=0.0)

    with backend._worker_locks.for_key(held.worker_key):
        cleaned = backend.cleanup_idle_workers(now=10.0)

    assert [worker.worker_id for worker in cleaned] == [free.worker_id]
    assert apps_api.deployments[held.worker_id].spec.replicas == 1


@pytest.mark.parametrize("change", ["touch", "ensure", "delete"])
def test_kubernetes_backend_cleanup_revalidates_list_snapshot(change: str) -> None:
    """A stale idle nomination cannot undo newer worker use or recreate deleted state."""
    backend, apps_api, core_api = _backend(idle_timeout_seconds=5.0)
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    stale_deployment = deepcopy(apps_api.deployments[handle.worker_id])
    if change == "touch":
        backend.touch_worker(handle.worker_key, now=9.0)
    elif change == "ensure":
        backend.ensure_worker(_spec(handle.worker_key), now=9.0)
    else:
        del apps_api.deployments[handle.worker_id]

    cleaned = backend._cleanup_idle_deployments([stale_deployment], now=10.0)

    assert cleaned == []
    assert handle.worker_id in core_api.services
    assert handle.worker_id in core_api.secrets
    if change != "delete":
        assert apps_api.deployments[handle.worker_id].spec.replicas == 1


def test_kubernetes_backend_cleanup_is_idempotent_for_already_idle_workers() -> None:
    """Cleanup should not report or patch workers that are already scaled to zero."""
    backend, apps_api, _core_api = _backend(idle_timeout_seconds=5.0)
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    deployment = apps_api.deployments[handle.worker_id]
    deployment.metadata.annotations["mindroom.ai/last-used-at"] = "0.0"
    deployment.metadata.annotations["mindroom.ai/worker-status"] = "ready"

    first_cleaned = backend.cleanup_idle_workers(now=10.0)
    patch_count_after_first_cleanup = len(apps_api.patched_bodies)
    second_cleaned = backend.cleanup_idle_workers(now=11.0)

    assert [worker.worker_key for worker in first_cleaned] == [_TEST_SCOPED_WORKER_KEY_A]
    assert second_cleaned == []
    assert len(apps_api.patched_bodies) == patch_count_after_first_cleanup


def test_kubernetes_backend_cleanup_idle_deletes_service_but_keeps_deployment() -> None:
    """Idle cleanup should scale down the worker and release its Service."""
    backend, apps_api, core_api = _backend()
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)

    cleaned = backend.cleanup_idle_workers(now=80.0)

    assert [worker.worker_key for worker in cleaned] == [_TEST_SCOPED_WORKER_KEY_A]
    assert cleaned[0].status == "idle"
    assert handle.worker_id in apps_api.deployments
    assert apps_api.deployments[handle.worker_id].spec.replicas == 0
    assert handle.worker_id not in core_api.services
    assert handle.worker_id not in core_api.secrets


def _wire_fake_apis(backend: _KubernetesWorkerBackend, apps_api: _FakeAppsApi, core_api: _FakeCoreApi) -> None:
    backend._resources.apps_api = apps_api
    backend._resources.core_api = core_api
    backend._resources.api_exception_cls = _FakeApiError


def _kubernetes_api_call_counts(apps_api: _FakeAppsApi, core_api: _FakeCoreApi) -> tuple[int, ...]:
    return (
        len(apps_api.read_names),
        len(apps_api.created_bodies),
        len(apps_api.patched_bodies),
        len(apps_api.deleted_names),
        len(core_api.read_service_names),
        len(core_api.created_bodies),
        len(core_api.read_secret_names),
        len(core_api.created_secret_bodies),
        len(core_api.patched_secret_bodies),
        len(core_api.deleted_secret_names),
    )


def test_kubernetes_backend_reuses_recent_ready_worker_with_one_metadata_patch() -> None:
    """A recently validated ready worker should skip cluster reconciliation."""
    backend, apps_api, core_api = _backend()
    first = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    calls_after_first_ensure = _kubernetes_api_call_counts(apps_api, core_api)

    second = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=20.0)

    assert second.worker_id == first.worker_id
    assert second.last_used_at == 20.0
    calls_after_second_ensure = _kubernetes_api_call_counts(apps_api, core_api)
    assert tuple(
        after - before for before, after in zip(calls_after_first_ensure, calls_after_second_ensure, strict=True)
    ) == (
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    assert apps_api.deployments[first.worker_id].metadata.annotations["mindroom.ai/last-used-at"] == "20.0"


def _write_two_shared_agents_config(tmp_path: Path, *, research_scope: str) -> RuntimePaths:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"""
agents:
  code:
    display_name: Code
    role: Code test
    model: default
    worker_scope: shared
  research:
    display_name: Research
    role: Research test
    model: default
    worker_scope: {research_scope}
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    return resolve_primary_runtime_paths(config_path=config_path, storage_path=tmp_path / "storage")


def test_kubernetes_backend_refuses_to_provision_before_a_config_is_applied(tmp_path: Path) -> None:
    """A dedicated worker never starts without the applied config's launch, and nothing is touched first."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    launch = _launch_of(backend)
    _BACKEND_LAUNCHES[backend] = None
    progress: list[WorkerReadyProgress] = []

    with pytest.raises(WorkerBackendError, match="applied config"):
        backend.ensure_worker(WorkerSpec(_TEST_SCOPED_WORKER_KEY_A), now=10.0, progress_sink=progress.append)

    assert _kubernetes_api_call_counts(apps_api, core_api) == (0,) * 10
    assert progress == []
    assert not runtime_paths.storage_root.exists()

    # Nor does a refused request evict the ready worker an applied launch cached.
    _BACKEND_LAUNCHES[backend] = launch
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=20.0)
    _BACKEND_LAUNCHES[backend] = None
    with pytest.raises(WorkerBackendError, match="applied config"):
        backend.ensure_worker(WorkerSpec(_TEST_SCOPED_WORKER_KEY_A), now=30.0)
    _BACKEND_LAUNCHES[backend] = launch
    deployment_reads = len(apps_api.read_names)
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=40.0)
    assert len(apps_api.read_names) == deployment_reads


def test_kubernetes_backend_provisions_a_waiting_request_from_the_launch_applied_when_it_gets_the_lock(
    tmp_path: Path,
) -> None:
    """A request queued behind the worker's lock while a newer config is applied provisions from the newer one."""
    runtime_paths = _write_two_shared_agents_config(tmp_path, research_scope="shared")
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    newer = _launch(_write_two_shared_agents_config(tmp_path, research_scope="user"))
    worker_lock = backend._worker_locks.for_key(_TEST_SCOPED_WORKER_KEY_A)
    handles: list[WorkerHandle] = []
    with worker_lock:
        waiting = threading.Thread(
            target=lambda: handles.append(backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)),
        )
        waiting.start()
        _BACKEND_LAUNCHES[backend] = newer
    waiting.join(timeout=30)
    assert not waiting.is_alive()

    deployment = apps_api.deployments[handles[0].worker_id]
    newer_backend, newer_apps_api, _ = _backend(runtime_paths=runtime_paths)
    _BACKEND_LAUNCHES[newer_backend] = newer
    newer_handle = newer_backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    assert (
        deployment.metadata.annotations[ANNOTATION_TEMPLATE_HASH]
        == newer_apps_api.deployments[newer_handle.worker_id].metadata.annotations[ANNOTATION_TEMPLATE_HASH]
    )


def test_kubernetes_backend_reprovisions_a_cached_worker_when_the_launch_changes(tmp_path: Path) -> None:
    """A new launch goes through provisioning, and another agent's change keeps this worker's pod."""
    runtime_paths = _write_two_shared_agents_config(tmp_path, research_scope="shared")
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    first = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    first_template_hash = apps_api.deployments[first.worker_id].metadata.annotations[ANNOTATION_TEMPLATE_HASH]
    deployment_reads_before = len(apps_api.read_names)

    changed = _launch(_write_two_shared_agents_config(tmp_path, research_scope="user"))
    assert changed.digest != _launch_of(backend).digest
    _BACKEND_LAUNCHES[backend] = changed
    backend.ensure_worker(WorkerSpec(_TEST_SCOPED_WORKER_KEY_A), now=20.0)

    # Provisioning reads the live Deployment, which the cached path never does.
    assert len(apps_api.read_names) > deployment_reads_before
    assert apps_api.deleted_names == []
    assert len(apps_api.created_bodies) == 1
    assert apps_api.deployments[first.worker_id].metadata.annotations[ANNOTATION_TEMPLATE_HASH] == first_template_hash


def test_kubernetes_backend_reuses_a_cached_worker_for_an_equal_launch(tmp_path: Path) -> None:
    """A launch rebuilt from the same applied config compares equal, so the cached worker is reused."""
    runtime_paths = _write_two_shared_agents_config(tmp_path, research_scope="shared")
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    calls_before = _kubernetes_api_call_counts(apps_api, core_api)

    rebuilt = _launch(runtime_paths)
    assert rebuilt is not _launch_of(backend)
    _BACKEND_LAUNCHES[backend] = rebuilt
    backend.ensure_worker(WorkerSpec(_TEST_SCOPED_WORKER_KEY_A), now=20.0)

    calls_after = _kubernetes_api_call_counts(apps_api, core_api)
    assert tuple(after - before for before, after in zip(calls_before, calls_after, strict=True)) == (
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )


def test_kubernetes_backend_reconciles_when_cached_worker_disappears() -> None:
    """A missing cached Deployment should fall back to full reconciliation."""
    backend, apps_api, _core_api = _backend()
    first = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    apps_api.deployments.pop(first.worker_id)

    recreated = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=20.0)

    assert recreated.status == "ready"
    assert len(apps_api.created_bodies) == 2


def test_kubernetes_backend_periodically_revalidates_cached_ready_worker() -> None:
    """The ready cache should bound how long external cluster drift can stay hidden."""
    backend, apps_api, core_api = _backend(idle_timeout_seconds=600.0)
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    calls_after_first_ensure = _kubernetes_api_call_counts(apps_api, core_api)

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=309.0)
    calls_before_revalidation = _kubernetes_api_call_counts(apps_api, core_api)
    assert calls_before_revalidation[0] == calls_after_first_ensure[0]
    assert calls_before_revalidation[2] == calls_after_first_ensure[2] + 1
    assert calls_before_revalidation[4:] == calls_after_first_ensure[4:]

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=310.0)
    calls_after_revalidation = _kubernetes_api_call_counts(apps_api, core_api)
    assert calls_after_revalidation[0] > calls_before_revalidation[0]
    assert calls_after_revalidation[4] > calls_before_revalidation[4]
    assert calls_after_revalidation[6] > calls_before_revalidation[6]


def test_kubernetes_backend_cached_touch_uses_one_metadata_patch() -> None:
    """A cached touch should persist usage without reading or reconciling cluster objects."""
    backend, apps_api, _core_api = _backend()
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    patch_count_after_ensure = len(apps_api.patched_bodies)
    read_count_after_ensure = len(apps_api.read_names)

    first_touch = backend.touch_worker(_TEST_SCOPED_WORKER_KEY_A, now=11.0)
    second_touch = backend.touch_worker(_TEST_SCOPED_WORKER_KEY_A, now=12.0)

    assert first_touch is not None
    assert second_touch is not None
    assert second_touch.last_used_at == 12.0
    assert len(apps_api.patched_bodies) == patch_count_after_ensure + 2
    assert len(apps_api.read_names) == read_count_after_ensure
    assert backend.list_workers(now=12.0)[0].last_used_at == 12.0
    assert apps_api.deployments[handle.worker_id].metadata.annotations["mindroom.ai/last-used-at"] == "12.0"
    assert apps_api.deployments[handle.worker_id].metadata.annotations[ANNOTATION_WORKER_KEY] == (
        _TEST_SCOPED_WORKER_KEY_A
    )


def test_kubernetes_backend_cached_touch_keeps_lifecycle_history_another_manager_wrote() -> None:
    """A cached touch writes only usage, so a restart another manager recorded on the Deployment survives it."""
    backend, apps_api, _core_api = _backend()
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    annotations = apps_api.deployments[handle.worker_id].metadata.annotations
    # Another manager, for example one built after a kubeconfig rotation, restarted the worker meanwhile.
    annotations["mindroom.ai/startup-count"] = "2"
    annotations["mindroom.ai/last-started-at"] = "11.5"
    annotations["mindroom.ai/failure-count"] = "1"

    backend.touch_worker(_TEST_SCOPED_WORKER_KEY_A, now=12.0)

    annotations = apps_api.deployments[handle.worker_id].metadata.annotations
    assert annotations["mindroom.ai/last-used-at"] == "12.0"
    assert annotations["mindroom.ai/worker-status"] == "ready"
    assert (
        annotations["mindroom.ai/startup-count"],
        annotations["mindroom.ai/last-started-at"],
        annotations["mindroom.ai/failure-count"],
    ) == ("2", "11.5", "1")


def test_kubernetes_backend_failure_invalidates_ready_cache() -> None:
    """A failed worker must take the full restart path on its next ensure."""
    backend, apps_api, core_api = _backend()
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    backend.record_failure(_TEST_SCOPED_WORKER_KEY_A, "worker failed", now=11.0)
    calls_after_failure = _kubernetes_api_call_counts(apps_api, core_api)

    restarted = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=12.0)

    assert restarted.status == "ready"
    assert restarted.startup_count == 2
    assert _kubernetes_api_call_counts(apps_api, core_api) != calls_after_failure


@pytest.mark.parametrize("replacement_starting", [False, True])
def test_kubernetes_broken_answer_rechecks_worker_without_stopping_it(
    monkeypatch: pytest.MonkeyPatch,
    *,
    replacement_starting: bool,
) -> None:
    """Recheck the existing Deployment, waiting for its pod if it is not yet ready."""
    backend, apps_api, _core_api = _backend()
    spec = _spec(_TEST_SCOPED_WORKER_KEY_A)
    health_reads = _answer_worker_health(backend, lambda: WORKER_PROTOCOL_VERSION)
    first = backend.ensure_worker(spec, now=10.0)
    deployment = apps_api.deployments[first.worker_id]
    if replacement_starting:
        deployment.status.ready_replicas = 0
    polls: list[float] = []

    def finish_starting(delay: float) -> None:
        assert deployment.spec.replicas == 1
        polls.append(delay)
        deployment.status.ready_replicas = 1

    monkeypatch.setattr(kubernetes_resources_module, "time", SimpleNamespace(time=time.time, sleep=finish_starting))
    apps_api.patched_bodies.clear()
    result = backend.record_failure(
        spec.worker_key,
        "answer broke off",
        now=11.0,
        startup_count=first.startup_count,
        stop=False,
    )

    assert apps_api.patched_bodies == []
    assert deployment.spec.replicas == 1
    assert result.status == ("starting" if replacement_starting else "ready")
    assert health_reads == [first.worker_id]

    verified = backend.ensure_worker(spec, now=12.0)

    assert verified.status == "ready"
    assert verified.startup_count == first.startup_count
    assert verified.incarnation == first.incarnation
    assert health_reads == [first.worker_id, first.worker_id]
    assert len(polls) == int(replacement_starting)
    assert all(
        cast("dict[str, object]", body.get("spec", {})).get("replicas", 1) == 1 for _, body in apps_api.patched_bodies
    )


@pytest.mark.parametrize("crashed", [False, True])
def test_kubernetes_backend_reconciles_drifted_idle_worker_template(tmp_path: Path, *, crashed: bool) -> None:
    """Reconciliation should recreate scaled-down workers whose pod template drifted from current config."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    if crashed:
        apps_api.deployments[handle.worker_id].status.ready_replicas = 0
    else:
        backend.cleanup_idle_workers(now=80.0)

    updated_backend, _, _ = _backend(runtime_paths=runtime_paths, resource_limits={"memory": "2Gi", "cpu": "1"})
    _wire_fake_apis(updated_backend, apps_api, core_api)

    reconciled = updated_backend.maintain_workers(now=90.0).reconciled

    assert [worker.worker_key for worker in reconciled] == [_TEST_SCOPED_WORKER_KEY_A]
    assert reconciled[0].status == "idle"
    assert apps_api.deleted_names == [handle.worker_id]
    assert len(apps_api.created_bodies) == 2
    recreated = apps_api.created_bodies[1]
    assert recreated["spec"]["replicas"] == 0
    container = recreated["spec"]["template"]["spec"]["containers"][0]
    assert container["resources"]["limits"] == {"memory": "2Gi", "cpu": "1"}
    assert recreated["metadata"]["annotations"]["mindroom.ai/created-at"] == "0.0"


def test_kubernetes_maintenance_without_a_launch_cleans_idle_workers_but_never_reconciles(tmp_path: Path) -> None:
    """Before an applied config exists, maintenance still scales idle workers down but renders nothing."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    updated_backend, _, _ = _backend(runtime_paths=runtime_paths, resource_limits={"memory": "2Gi", "cpu": "1"})
    _wire_fake_apis(updated_backend, apps_api, core_api)

    _BACKEND_LAUNCHES[updated_backend] = None
    maintenance = updated_backend.maintain_workers(now=90.0)

    assert [worker.worker_key for worker in maintenance.cleaned] == [_TEST_SCOPED_WORKER_KEY_A]
    assert maintenance.reconciled == ()
    assert apps_api.deployments[handle.worker_id].spec.replicas == 0
    assert apps_api.deleted_names == []
    assert len(apps_api.created_bodies) == 1


def test_kubernetes_maintenance_reconciles_against_the_launch_it_is_given(tmp_path: Path) -> None:
    """A scaled-down worker is re-rendered from the pass's launch, here a new tool validation snapshot."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    backend.cleanup_idle_workers(now=80.0)
    assert backend.maintain_workers(now=85.0).reconciled == ()
    updated_snapshot = deepcopy(_TEST_TOOL_VALIDATION_SNAPSHOT)
    updated_snapshot["calculator"]["runtime_loadable"] = False
    updated_launch = _launch(runtime_paths, tool_validation_snapshot=updated_snapshot)

    _BACKEND_LAUNCHES[backend] = updated_launch
    reconciled = backend.maintain_workers(now=90.0).reconciled

    assert [worker.worker_key for worker in reconciled] == [_TEST_SCOPED_WORKER_KEY_A]
    assert apps_api.deleted_names == [handle.worker_id]
    recreated_annotations = apps_api.created_bodies[1]["spec"]["template"]["metadata"]["annotations"]
    assert recreated_annotations[_ANNOTATION_STARTUP_MANIFEST_HASH] == startup_manifest_sha256(
        backend._resources._worker_runtime_paths(
            worker_key=_TEST_SCOPED_WORKER_KEY_A,
            state_subpath=backend._state_subpath(_TEST_SCOPED_WORKER_KEY_A),
        ),
        tool_validation_snapshot=updated_snapshot,
        public_runtime=True,
        eager_setup_plugins=[],
    )


def test_kubernetes_backend_recreates_ready_worker_for_changed_runtime_class(tmp_path: Path) -> None:
    """An existing worker cannot be adopted across a RuntimeClass boundary."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    updated_backend, _, _ = _backend(runtime_paths=runtime_paths, runtime_class_name="sandboxed")
    _wire_fake_apis(updated_backend, apps_api, core_api)

    recreated = updated_backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert recreated.worker_key == _TEST_SCOPED_WORKER_KEY_A
    assert apps_api.deleted_names == [handle.worker_id]
    assert apps_api.created_bodies[-1]["spec"]["template"]["spec"]["runtimeClassName"] == "sandboxed"


def test_kubernetes_runtime_class_assertion_refreshes_backend_without_recreating_worker(tmp_path: Path) -> None:
    """Changing mount admission refreshes the manager, not pod templates or script recovery authority."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "storage")
    backend, apps_api, core_api = _backend(runtime_paths=paths, runtime_class_name="runc-overhead")
    updated, _, _ = _backend(
        runtime_paths=paths,
        runtime_class_name="runc-overhead",
        runtime_class_preserves_inodes=True,
    )
    _wire_fake_apis(updated, apps_api, core_api)
    signature = kubernetes_config_module.kubernetes_backend_config_signature
    before = signature(backend.config, paths, auth_token=_TEST_AUTH_TOKEN, storage_root=paths.storage_root)
    after = signature(updated.config, paths, auth_token=_TEST_AUTH_TOKEN, storage_root=paths.storage_root)
    assert "runtime-class-preserves-inodes" not in before
    assert tuple(part for part in after if part != "runtime-class-preserves-inodes") == before
    assert after != before
    assert updated.script_recovery_signature() == backend.script_recovery_signature()
    recovery_config = updated._script_recovery_payload()["config"]
    assert isinstance(recovery_config, dict)
    assert "runtime_class_preserves_inodes" not in recovery_config

    spec = _spec(_TEST_SCOPED_WORKER_KEY_A)
    original = backend.ensure_worker(spec, now=0.0)
    assert updated.ensure_worker(spec, now=10.0).worker_id == original.worker_id
    assert apps_api.deleted_names == []
    assert len(apps_api.created_bodies) == 1


def test_kubernetes_backend_maintenance_lists_deployments_once(tmp_path: Path) -> None:
    """Cleanup and reconciliation should share one lightweight Kubernetes list response."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    updated_backend, _, _ = _backend(runtime_paths=runtime_paths, resource_limits={"memory": "2Gi", "cpu": "1"})
    _wire_fake_apis(updated_backend, apps_api, core_api)
    list_count_before = len(apps_api.list_label_selectors)

    maintenance = updated_backend.maintain_workers(now=80.0)

    assert len(apps_api.list_label_selectors) == list_count_before + 1
    assert apps_api.raw_list_count == 1
    assert [worker.worker_key for worker in maintenance.cleaned] == [_TEST_SCOPED_WORKER_KEY_A]
    assert [worker.worker_key for worker in maintenance.reconciled] == [_TEST_SCOPED_WORKER_KEY_A]


def test_kubernetes_backend_reconcile_defers_running_workers(tmp_path: Path) -> None:
    """Reconciliation should leave running workers to the ensure-time template-hash check."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)

    updated_backend, _, _ = _backend(runtime_paths=runtime_paths, resource_limits={"memory": "2Gi", "cpu": "1"})
    _wire_fake_apis(updated_backend, apps_api, core_api)

    reconciled = updated_backend.maintain_workers(now=10.0).reconciled

    assert reconciled == ()
    assert apps_api.deleted_names == []
    assert len(apps_api.created_bodies) == 1


def test_kubernetes_backend_reconcile_leaves_unchanged_templates_alone(tmp_path: Path) -> None:
    """Reconciliation should not touch scaled-down workers whose template still matches current config."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    backend.cleanup_idle_workers(now=80.0)
    patch_count_after_cleanup = len(apps_api.patched_bodies)

    unchanged_backend, _, _ = _backend(runtime_paths=runtime_paths)
    _wire_fake_apis(unchanged_backend, apps_api, core_api)

    reconciled = unchanged_backend.maintain_workers(now=90.0).reconciled

    assert reconciled == ()
    assert apps_api.deleted_names == []
    assert len(apps_api.created_bodies) == 1
    assert len(apps_api.patched_bodies) == patch_count_after_cleanup


def test_kubernetes_backend_reconcile_disabled_by_config(tmp_path: Path) -> None:
    """Disabling pod-template reconciliation should keep drifted scaled-down workers untouched."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    backend.cleanup_idle_workers(now=80.0)

    updated_backend, _, _ = _backend(
        runtime_paths=runtime_paths,
        resource_limits={"memory": "2Gi", "cpu": "1"},
        reconcile_pod_templates=False,
    )
    _wire_fake_apis(updated_backend, apps_api, core_api)

    reconciled = updated_backend.maintain_workers(now=90.0).reconciled

    assert reconciled == ()
    assert apps_api.deleted_names == []
    assert len(apps_api.created_bodies) == 1


def test_kubernetes_backend_reconcile_uses_persisted_private_visibility(tmp_path: Path) -> None:
    """Reconciliation should rebuild the private workspace mount from persisted visibility."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    worker_key = resolve_worker_key(
        "user_agent",
        ToolExecutionIdentity(
            channel="matrix",
            agent_name="mind",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
            tenant_id="tenant-123",
        ),
        agent_name="mind",
    )
    assert worker_key is not None
    private_workspace = _materialize_private_workspace(backend.storage_root, worker_key, "@alice:example.org")
    backend.ensure_worker(_spec(worker_key, private_agent_names=frozenset({"mind"})), now=0.0)
    backend.cleanup_idle_workers(now=80.0)

    unchanged_backend, _, _ = _backend(runtime_paths=runtime_paths)
    _wire_fake_apis(unchanged_backend, apps_api, core_api)
    assert unchanged_backend.maintain_workers(now=90.0).reconciled == ()

    updated_backend, _, _ = _backend(runtime_paths=runtime_paths, resource_limits={"memory": "2Gi", "cpu": "1"})
    _wire_fake_apis(updated_backend, apps_api, core_api)

    reconciled = updated_backend.maintain_workers(now=100.0).reconciled

    assert [worker.worker_key for worker in reconciled] == [worker_key]
    recreated = apps_api.created_bodies[-1]
    assert recreated["metadata"]["annotations"][_ANNOTATION_PRIVATE_AGENT_NAMES] == '["mind"]'
    assert f"/app/worker/{private_workspace.relative_to(backend.storage_root).as_posix()}" in _storage_mounts(recreated)


def test_kubernetes_backend_reconcile_uses_persisted_script_state_scope(tmp_path: Path) -> None:
    """Template reconciliation must preserve a script worker's private workspace mount."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    state_scope_worker_key = "v1:tenant-123:user_agent:~@alice:example.org:mind"
    worker_key = script_worker_key_for_run(state_scope_worker_key, f"script-{'a' * 32}")
    private_workspace = _materialize_private_workspace(
        backend.storage_root,
        state_scope_worker_key,
        "@alice:example.org",
    )
    backend.ensure_worker(
        _spec(
            worker_key,
            private_agent_names=frozenset({"mind"}),
            state_scope_worker_key=state_scope_worker_key,
        ),
        now=0.0,
    )
    backend.cleanup_idle_workers(now=80.0)

    updated_backend, _, _ = _backend(runtime_paths=runtime_paths, resource_limits={"memory": "2Gi", "cpu": "1"})
    _wire_fake_apis(updated_backend, apps_api, core_api)

    reconciled = updated_backend.maintain_workers(now=100.0).reconciled

    assert [worker.worker_key for worker in reconciled] == [worker_key]
    recreated = apps_api.created_bodies[-1]
    assert recreated["metadata"]["annotations"][_ANNOTATION_STATE_SCOPE_WORKER_KEY] == state_scope_worker_key
    assert f"/app/worker/{private_workspace.relative_to(backend.storage_root).as_posix()}" in _storage_mounts(recreated)


def test_kubernetes_backend_reconcile_revalidates_live_state_before_recreating(tmp_path: Path) -> None:
    """A worker provisioned between the list snapshot and the lock must not be scaled back down."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    backend.cleanup_idle_workers(now=80.0)
    stale_deployments = backend._resources.list_deployments()

    updated_backend, _, _ = _backend(runtime_paths=runtime_paths, resource_limits={"memory": "2Gi", "cpu": "1"})
    _wire_fake_apis(updated_backend, apps_api, core_api)
    updated_backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=85.0)

    def _stale_snapshot(*, request_timeout: float | None) -> list[kubernetes_resources_module._DeploymentSnapshot]:
        assert request_timeout is None
        return stale_deployments

    updated_backend._resources.list_deployments = _stale_snapshot

    reconciled = updated_backend.maintain_workers(now=90.0).reconciled

    assert reconciled == ()
    live_deployment = apps_api.deployments[handle.worker_id]
    assert int(live_deployment.spec.replicas) == 1
    assert live_deployment.metadata.annotations[ANNOTATION_WORKER_KEY] == _TEST_SCOPED_WORKER_KEY_A
    assert (
        live_deployment.metadata.annotations[ANNOTATION_TEMPLATE_HASH]
        != (stale_deployments[0].metadata.annotations or {})[ANNOTATION_TEMPLATE_HASH]
    )


def test_kubernetes_backend_reconcile_defers_user_agent_workers_without_persisted_visibility(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """User-agent workers without persisted visibility defer to ensure-time recreation without warning each pass."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    worker_key = resolve_worker_key(
        "user_agent",
        ToolExecutionIdentity(
            channel="matrix",
            agent_name="mind",
            requester_id="@alice:example.org",
            room_id="!room:example.org",
            thread_id=None,
            resolved_thread_id=None,
            session_id=None,
            tenant_id="tenant-123",
        ),
        agent_name="mind",
    )
    handle = backend.ensure_worker(_spec(worker_key, private_agent_names=frozenset({"mind"})), now=0.0)
    backend.cleanup_idle_workers(now=80.0)
    del apps_api.deployments[handle.worker_id].metadata.annotations[_ANNOTATION_PRIVATE_AGENT_NAMES]

    updated_backend, _, _ = _backend(runtime_paths=runtime_paths, resource_limits={"memory": "2Gi", "cpu": "1"})
    _wire_fake_apis(updated_backend, apps_api, core_api)

    with caplog.at_level("WARNING", logger=kubernetes_backend_module.__name__):
        reconciled = updated_backend.maintain_workers(now=90.0).reconciled

    assert reconciled == ()
    assert apps_api.deleted_names == []
    assert len(apps_api.created_bodies) == 1
    assert caplog.records == []


def test_kubernetes_backend_config_reads_reconcile_pod_templates_from_env(tmp_path: Path) -> None:
    """Pod-template reconciliation defaults on and is disabled through runtime env."""
    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    base_env = (
        "MINDROOM_WORKER_BACKEND=kubernetes\n"
        "MINDROOM_KUBERNETES_WORKER_IMAGE=test-image\n"
        "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME=test-pvc\n"
    )
    (config_dir / ".env").write_text(base_env, encoding="utf-8")

    default_config = KubernetesWorkerBackendConfig.from_runtime(resolve_primary_runtime_paths(config_path=config_path))

    assert default_config.reconcile_pod_templates is True

    (config_dir / ".env").write_text(
        base_env + "MINDROOM_KUBERNETES_WORKER_RECONCILE_POD_TEMPLATES=false\n",
        encoding="utf-8",
    )

    disabled_config = KubernetesWorkerBackendConfig.from_runtime(
        resolve_primary_runtime_paths(config_path=config_path),
    )

    assert disabled_config.reconcile_pod_templates is False


def test_kubernetes_worker_lookup_reads_one_deployment_and_checks_ownership() -> None:
    """An exact lookup reads only the expected Deployment and rejects a mismatched annotation."""
    backend, apps_api, _core_api = _backend()
    running = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    apps_api.read_names.clear()
    prior_lists = apps_api.raw_list_count

    worker = backend.get_worker(running.worker_key, now=61.0)

    assert worker is not None
    assert worker.worker_id == running.worker_id
    assert worker.status == "idle"
    assert worker.last_used_at == running.last_used_at
    assert apps_api.read_names == [running.worker_id]

    deployment = apps_api.deployments[running.worker_id]
    deployment.metadata.annotations[ANNOTATION_WORKER_KEY] = _TEST_SCOPED_WORKER_KEY_B
    assert backend.get_worker(running.worker_key, now=61.0) is None
    del apps_api.deployments[running.worker_id]
    assert backend.get_worker(running.worker_key, now=61.0) is None
    assert apps_api.read_names == [running.worker_id] * 3
    assert apps_api.raw_list_count == prior_lists


@pytest.mark.parametrize("label", ["mindroom.ai/tenant", "mindroom.ai/component"])
def test_kubernetes_worker_lookup_rejects_deployment_outside_discovery_scope(label: str) -> None:
    """A matching worker key is not enough when the Deployment would be excluded by the fleet selector."""
    backend, apps_api, _core_api = _backend()
    running = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    deployment = apps_api.deployments[running.worker_id]
    assert label in deployment.metadata.labels
    deployment.metadata.labels[label] = "other"
    assert backend.list_workers() == []
    apps_api.read_names.clear()
    prior_lists = apps_api.raw_list_count

    assert backend.get_worker(running.worker_key) is None

    assert apps_api.read_names == [running.worker_id]
    assert apps_api.raw_list_count == prior_lists


def test_kubernetes_backend_list_workers_is_scoped_to_backend_labels() -> None:
    """Worker discovery should stay confined to this backend's label set within a shared namespace."""
    backend, apps_api, _core_api = _backend()
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)

    unrelated_body = deepcopy(apps_api.created_bodies[0])
    unrelated_name = "mindroom-worker-unrelated"
    unrelated_body["metadata"]["name"] = unrelated_name
    unrelated_body["metadata"]["annotations"]["mindroom.ai/worker-key"] = _TEST_SCOPED_WORKER_KEY_B
    unrelated_body["metadata"]["labels"]["mindroom.ai/tenant"] = "other"
    unrelated_body["metadata"]["labels"]["mindroom.ai/worker-id"] = unrelated_name
    unrelated_body["spec"]["selector"]["matchLabels"]["mindroom.ai/tenant"] = "other"
    unrelated_body["spec"]["selector"]["matchLabels"]["mindroom.ai/worker-id"] = unrelated_name
    unrelated_body["spec"]["template"]["metadata"]["labels"]["mindroom.ai/tenant"] = "other"
    unrelated_body["spec"]["template"]["metadata"]["labels"]["mindroom.ai/worker-id"] = unrelated_name
    unrelated_body["spec"]["replicas"] = 1
    unrelated = _to_namespace(unrelated_body)
    unrelated.metadata.generation = 1
    unrelated.status = SimpleNamespace(ready_replicas=1, observed_generation=1)
    apps_api.deployments[unrelated_name] = unrelated

    workers = backend.list_workers(now=10.0)

    assert [worker.worker_key for worker in workers] == [handle.worker_key]
    assert apps_api.list_label_selectors[-1] == (
        "app.kubernetes.io/managed-by=mindroom,"
        "app.kubernetes.io/name=mindroom-worker,"
        "mindroom.ai/component=worker,"
        "mindroom.ai/tenant=test"
    )


@pytest.mark.parametrize("replicas", [0, 1])
@pytest.mark.parametrize("custom_labels", [False, True])
def test_storage_preflight_rejects_deployments_without_mutation(replicas: int, custom_labels: bool) -> None:
    """Remaining controllers block migration even when scaled down or custom labels changed."""
    backend, apps_api, core_api = _backend(owner_deployment_name="mindroom-primary")
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=0.0)
    deployment = apps_api.deployments[handle.worker_id]
    deployment.spec.replicas = replicas
    if custom_labels:
        deployment.metadata.labels["mindroom.ai/tenant"] = "historical"
        deployment.metadata.labels["mindroom.ai/component"] = "custom"
    sentinel = backend.storage_root / "credentials" / "sentinel.bin"
    sentinel.parent.mkdir(parents=True, exist_ok=True)
    sentinel.write_bytes(b"retained credential bytes")
    services, secrets = deepcopy(core_api.services), deepcopy(core_api.secrets)
    with pytest.raises(WorkerBackendError, match=r"(?i)remove|absent"):
        backend._resources.check_workers_absent_for_storage_upgrade(timeout_seconds=5.0)
    assert apps_api.deleted_names == []
    assert apps_api.deployments[handle.worker_id] is deployment
    assert core_api.services == services
    assert core_api.secrets == secrets
    assert sentinel.read_bytes() == b"retained credential bytes"


@pytest.mark.parametrize("kind", ["replicaset", "pod"])
def test_storage_preflight_rejects_orphaned_controllers_and_terminating_pods(kind: str) -> None:
    """Deleting a Deployment does not prove its child controllers and Pods have disappeared."""
    backend, apps_api, core_api = _backend()
    item = _to_namespace(
        {
            "metadata": {
                "name": "lingering-worker",
                "labels": {"mindroom.ai/worker-id": "lingering-worker", "mindroom.ai/component": "custom"},
                "deletionTimestamp": "2026-01-01T00:00:00Z",
            },
        },
    )
    inventory = apps_api.replica_sets if kind == "replicaset" else core_api.pods
    inventory["lingering-worker"] = item
    with pytest.raises(WorkerBackendError, match=r"(?i)remove|absent"):
        backend._resources.check_workers_absent_for_storage_upgrade(timeout_seconds=5.0)
    assert apps_api.deleted_names == []
    assert inventory["lingering-worker"] is item


def test_storage_preflight_accepts_empty_worker_inventory_without_owner() -> None:
    """Absence does not need ownership proof and ignores non-worker resources."""
    backend, apps_api, core_api = _backend()
    core_api.pods["other"] = _to_namespace({"metadata": {"name": "other", "labels": {}}})
    backend._resources.check_workers_absent_for_storage_upgrade(timeout_seconds=5.0)
    assert apps_api.deleted_names == []
    assert core_api.pods["other"].metadata.name == "other"


@pytest.mark.parametrize("kind", ["deployment", "replicaset", "pod"])
@pytest.mark.parametrize(
    "payload",
    [b"invalid", b"{}", b'{"items": null}', b'{"items": [], "metadata": {"continue": "next"}}'],
)
def test_storage_preflight_rejects_invalid_or_incomplete_inventory(
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    payload: bytes,
) -> None:
    """Only a complete empty list can establish absence for each resource kind."""
    backend, apps_api, core_api = _backend()
    api = core_api if kind == "pod" else apps_api
    response = _FakeRawResponse(payload)
    monkeypatch.setattr(
        api,
        f"list_namespaced_{kind if kind != 'replicaset' else 'replica_set'}",
        lambda *_args, **_kwargs: response,
    )
    with pytest.raises(WorkerBackendError):
        backend._resources.check_workers_absent_for_storage_upgrade(timeout_seconds=5.0)
    assert response.released
    assert apps_api.deleted_names == []


@pytest.mark.parametrize("kind", ["deployment", "replica_set", "pod"])
def test_storage_preflight_blocks_api_failure(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """Missing list permission or an unavailable API blocks startup without mutation."""
    backend, apps_api, core_api = _backend()
    api = core_api if kind == "pod" else apps_api

    def fail(*_args: object, **_kwargs: object) -> None:
        raise _FakeApiError(403)

    monkeypatch.setattr(api, f"list_namespaced_{kind}", fail)
    with pytest.raises(WorkerBackendError):
        backend._resources.check_workers_absent_for_storage_upgrade(timeout_seconds=5.0)
    assert apps_api.deleted_names == []


def test_storage_preflight_uses_one_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    """A late empty response cannot authorize migration after the deadline."""
    backend, apps_api, _core_api = _backend()
    now = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    def late(*_args: object, **kwargs: object) -> _FakeRawResponse:
        assert 0.0 < kwargs["_request_timeout"] <= 5.0
        assert kwargs["limit"] == 1
        now[0] = 6.0
        return _FakeRawResponse(b'{"items": []}')

    monkeypatch.setattr(apps_api, "list_namespaced_deployment", late)
    with pytest.raises(WorkerBackendError, match="timed out"):
        backend._resources.check_workers_absent_for_storage_upgrade(timeout_seconds=5.0)


def test_kubernetes_backend_touch_only_patches_deployment_metadata() -> None:
    """Refreshing worker usage must not mutate the pod template and trigger a rollout."""
    backend, apps_api, _core_api = _backend()
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    touched = backend.touch_worker(_TEST_SCOPED_WORKER_KEY_A, now=25.0)

    assert touched is not None
    patch_name, patch_body = apps_api.patched_bodies[-1]
    assert patch_name == handle.worker_id
    assert patch_body["metadata"]["annotations"]["mindroom.ai/last-used-at"] == "25.0"
    assert "template" not in patch_body.get("spec", {})


def test_kubernetes_backend_touch_revives_idle_worker_and_clears_stale_failure_reason() -> None:
    """A touch must revive an idle worker and drop a lingering failure reason."""
    backend, apps_api, _core_api = _backend()
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    deployment = apps_api.deployments[handle.worker_id]
    deployment.metadata.annotations["mindroom.ai/worker-status"] = "idle"
    deployment.metadata.annotations["mindroom.ai/failure-reason"] = "boom"

    touched = backend.touch_worker(_TEST_SCOPED_WORKER_KEY_A, now=25.0)

    assert touched is not None
    assert touched.status == "ready"
    assert touched.failure_reason is None


def test_kubernetes_backend_reensure_after_failure_clears_the_failure_reason() -> None:
    """A worker started again after a failure reports no stale failure reason, in its handle or in listings."""
    backend, apps_api, _core_api = _backend()
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    backend.record_failure(_TEST_SCOPED_WORKER_KEY_A, "boom", now=11.0)

    restarted = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=12.0)

    assert (restarted.status, restarted.failure_reason) == ("ready", None)
    listed = backend.list_workers(now=13.0)[0]
    assert (listed.status, listed.failure_reason) == ("ready", None)
    assert apps_api.deployments[handle.worker_id].metadata.annotations.get("mindroom.ai/failure-reason", "") == ""


def test_kubernetes_backend_pins_workers_to_control_plane_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dedicated workers should co-locate with the control-plane pod when using a shared RWO PVC."""
    backend, apps_api, core_api = _backend(colocate_with_control_plane_node=True)
    core_api.pods["mindroom-control-plane"] = SimpleNamespace(
        metadata=SimpleNamespace(name="mindroom-control-plane"),
        spec=SimpleNamespace(node_name="gke-chat-node-1"),
    )
    monkeypatch.setenv("HOSTNAME", "mindroom-control-plane")

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    deployment = apps_api.created_bodies[0]
    assert deployment["spec"]["template"]["spec"]["nodeName"] == "gke-chat-node-1"


def test_kubernetes_backend_uses_explicit_worker_node_name_when_configured() -> None:
    """Dedicated workers should honor an explicit node pin without querying the control-plane pod."""
    backend, apps_api, _core_api = _backend(node_name="gke-chat-node-2")

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    deployment = apps_api.created_bodies[0]
    assert deployment["spec"]["template"]["spec"]["nodeName"] == "gke-chat-node-2"


def test_kubernetes_backend_does_not_pin_workers_when_colocation_disabled() -> None:
    """RWX-capable deployments should be able to omit node pinning entirely."""
    backend, apps_api, _core_api = _backend()

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    deployment = apps_api.created_bodies[0]
    assert "nodeName" not in deployment["spec"]["template"]["spec"]


def test_kubernetes_backend_records_failed_startup_state() -> None:
    """Workers that never become ready should surface as failed instead of starting forever."""
    backend, apps_api, _core_api = _backend()
    error_message = "worker never became ready"

    def _boom(
        _self: object,
        _deployment_name: str,
        *,
        timeout_seconds: float,
        deployment_ready_fn: object,
        on_poll_tick: object | None = None,
    ) -> object:
        del timeout_seconds, deployment_ready_fn, on_poll_tick
        raise WorkerBackendError(error_message)

    backend._resources.wait_for_ready = MethodType(_boom, backend._resources)

    with pytest.raises(WorkerBackendError, match=error_message):
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    worker_id = next(iter(apps_api.deployments))
    deployment = apps_api.deployments[worker_id]
    assert deployment.metadata.annotations["mindroom.ai/worker-status"] == "failed"
    assert deployment.metadata.annotations["mindroom.ai/failure-reason"] == error_message
    assert deployment.metadata.annotations["mindroom.ai/failure-count"] == "1"
    assert deployment.spec.replicas == 0

    handle = backend.list_workers(now=11.0)[0]
    assert handle.status == "failed"
    assert handle.failure_reason == error_message
    assert worker_id not in _core_api.services
    assert worker_id not in _core_api.secrets


@pytest.mark.parametrize("stale_protocol", [0, 3], ids=["no-protocol", "before-environment-removals"])
def test_kubernetes_stale_worker_is_recreated_before_a_call_reaches_it(stale_protocol: int) -> None:
    """A new worker pod that speaks an older protocol is replaced once, so its new pod pulls the image again."""
    backend, apps_api, _core_api = _backend()
    reads = _answer_worker_health(
        backend,
        lambda: WORKER_PROTOCOL_VERSION if len(apps_api.created_bodies) > 1 else stale_protocol,
    )

    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert handle.status == "ready"
    assert handle.startup_count == 2
    assert apps_api.deleted_names == [handle.worker_id]
    assert len(apps_api.created_bodies) == 2
    assert reads == [handle.worker_id, handle.worker_id]


def test_kubernetes_stale_running_worker_is_recreated_after_primary_restart() -> None:
    """A worker left running from an older release under the same image tag is replaced on its next use."""
    backend, apps_api, _core_api = _backend()
    first_handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    assert first_handle.startup_count == 1
    # Manager replacement, as on a primary restart, forgets which workers were already checked.
    backend.shutdown()
    _answer_worker_health(backend, lambda: WORKER_PROTOCOL_VERSION if len(apps_api.created_bodies) > 1 else 3)

    recovered_handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=20.0)

    assert recovered_handle.status == "ready"
    assert recovered_handle.startup_count == 2
    assert recovered_handle.last_started_at == 20.0
    assert apps_api.deleted_names == [first_handle.worker_id]
    assert len(apps_api.created_bodies) == 2
    assert apps_api.created_bodies[-1]["metadata"]["annotations"]["mindroom.ai/created-at"] == "10.0"


def test_kubernetes_stale_worker_replacement_is_not_retried() -> None:
    """A replacement pod with the same protocol mismatch fails the worker after one recreate."""
    backend, apps_api, core_api = _backend()
    _answer_worker_health(backend, lambda: 3)

    with pytest.raises(WorkerBackendError, match=f"expected worker protocol {WORKER_PROTOCOL_VERSION}, got 3") as exc:
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert str(exc.value).startswith("Kubernetes worker image 'ghcr.io/mindroom-ai/mindroom:latest' is incompatible")
    assert "Use a worker image built for this MindRoom release." in str(exc.value)
    assert str(exc.value).endswith(
        "set the worker image pull policy to Always (https://docs.mindroom.chat/deployment/kubernetes/#worker-settings).",
    )
    worker_id = next(iter(apps_api.deployments))
    assert apps_api.deleted_names == [worker_id]
    assert len(apps_api.created_bodies) == 2
    deployment = apps_api.deployments[worker_id]
    assert deployment.metadata.annotations["mindroom.ai/worker-status"] == "failed"
    assert deployment.spec.replicas == 0
    assert worker_id not in core_api.services


def test_kubernetes_stale_running_worker_is_refused_when_its_replacement_is_still_stale() -> None:
    """A ready worker from an older release whose replacement lands on a cached old image is marked failed."""
    backend, apps_api, core_api = _backend()
    first_handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    assert first_handle.status == "ready"
    # Manager replacement, as on a primary restart, forgets which workers were already checked.
    backend.shutdown()
    # Under the default `IfNotPresent` the replacement pod reuses the node's cached old image.
    _answer_worker_health(backend, lambda: 3)
    _install_real_elapsed_wait_for_ready(backend, ready_after_seconds=1.6)
    events: list[WorkerReadyProgress] = []

    with pytest.raises(WorkerBackendError, match=f"expected worker protocol {WORKER_PROTOCOL_VERSION}, got 3"):
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=20.0, progress_sink=events.append)

    worker_id = first_handle.worker_id
    assert apps_api.deleted_names == [worker_id]
    assert len(apps_api.created_bodies) == 2
    deployment = apps_api.deployments[worker_id]
    assert deployment.metadata.annotations["mindroom.ai/worker-status"] == "failed"
    assert deployment.spec.replicas == 0
    assert worker_id not in core_api.services
    assert [event.phase for event in events] == ["cold_start", "failed"]


def test_kubernetes_stale_worker_refusal_under_always_blames_no_cached_copy() -> None:
    """Under pull policy Always a replacement pulls the tag again, so a stale replacement means the tag itself is old."""
    backend, apps_api, _core_api = _backend(image_pull_policy="Always")
    _answer_worker_health(backend, lambda: 3)

    with pytest.raises(WorkerBackendError, match="got 3") as exc:
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert str(exc.value).endswith("Use a worker image built for this MindRoom release.")
    assert len(apps_api.created_bodies) == 2


@pytest.mark.parametrize("protocol_offset", [-1, 1], ids=["older", "newer"])
def test_kubernetes_incompatible_alternate_worker_names_only_its_public_alias(protocol_offset: int) -> None:
    """A digest-pinned environment's mismatch names its alias and gives no mutable-tag troubleshooting hint."""
    backend, apps_api, _core_api = _backend()
    image = "runner/tools@sha256:" + "a" * 64
    environment = WorkerEnvironment("tools", image, "Extra tools")
    key = named_worker_key(_TEST_SCOPED_WORKER_KEY_A, "a" * 32)
    protocol = WORKER_PROTOCOL_VERSION + protocol_offset
    _answer_worker_health(backend, lambda: protocol)

    with pytest.raises(WorkerBackendError, match=f"got {protocol} ") as exc:
        backend.ensure_worker(WorkerSpec(key, sandbox=WorkerSandboxConfig(), environment=environment), now=10.0)

    reason = str(exc.value)
    assert reason.startswith("Kubernetes worker environment 'tools' is incompatible")
    assert "runner/tools" not in reason
    assert "sha256:" not in reason
    assert backend.config.image not in reason
    assert "mutable tag" not in reason
    assert "pull policy" not in reason
    assert len(apps_api.created_bodies) == 2
    deployment = next(iter(apps_api.deployments.values()))
    assert deployment.metadata.annotations["mindroom.ai/failure-reason"] == reason


@pytest.mark.parametrize("image_pull_policy", ["IfNotPresent", "Always"])
def test_kubernetes_newer_worker_refusal_says_to_run_the_primary_on_its_release(image_pull_policy: str) -> None:
    """A worker that started from a newer tag than the primary is refused with the fix on the primary's side."""
    backend, apps_api, _core_api = _backend(image_pull_policy=image_pull_policy)
    newer_protocol = WORKER_PROTOCOL_VERSION + 1
    _answer_worker_health(backend, lambda: newer_protocol)

    with pytest.raises(WorkerBackendError, match=f"got {newer_protocol} ") as exc:
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert str(exc.value).endswith(
        "The worker image comes from a newer MindRoom release: "
        "upgrade this runtime to the worker's release, or pin both to one release tag. "
        "For example, when this runtime's pod runs the same mutable tag such as ':latest' and pulls it on every start, "
        "restarting the pod picks up the worker's release.",
    )
    assert "pull policy" not in str(exc.value)
    assert len(apps_api.created_bodies) == 2


def test_kubernetes_worker_health_read_waits_for_a_successful_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Service may route nowhere for a moment after the Deployment turns ready, so the read retries."""
    backend, _apps_api, _core_api = _backend()
    answers: list[httpx.Response | httpx.HTTPError] = [
        httpx.ConnectError("no endpoints yet"),
        httpx.Response(503),
        httpx.Response(200, json={"status": "ok"}),
    ]
    urls: list[str] = []

    class _HealthClient:
        def __init__(self, *, timeout: float) -> None:
            assert timeout > 0

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get(self, url: str, *, timeout: httpx.Timeout) -> httpx.Response:
            assert timeout.connect is not None
            urls.append(url)
            answer = answers.pop(0)
            if isinstance(answer, httpx.HTTPError):
                raise answer
            return answer

    monkeypatch.setattr(httpx, "Client", _HealthClient)
    monkeypatch.setattr(kubernetes_resources_module, "_READY_POLL_INTERVAL_SECONDS", 0.0)

    response = kubernetes_resources_module.KubernetesResourceManager.read_worker_health(
        backend._resources,
        "mindroom-worker-abc",
        timeout_seconds=5.0,
    )

    assert response.status_code == 200
    assert urls == ["http://mindroom-worker-abc.chat.svc.cluster.local:8766/healthz"] * 3


def test_kubernetes_worker_health_read_times_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker that never answers its health check fails the read instead of handing out its endpoint."""
    backend, _apps_api, _core_api = _backend()

    class _UnreachableClient:
        def __init__(self, *, timeout: float) -> None:
            assert timeout > 0

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get(self, _url: str, *, timeout: httpx.Timeout) -> httpx.Response:  # noqa: ARG002
            message = "connection refused"
            raise httpx.ConnectError(message)

    monkeypatch.setattr(httpx, "Client", _UnreachableClient)
    monkeypatch.setattr(kubernetes_resources_module, "_READY_POLL_INTERVAL_SECONDS", 0.0)

    with pytest.raises(WorkerStartTimeoutError, match="did not answer its health check"):
        kubernetes_resources_module.KubernetesResourceManager.read_worker_health(
            backend._resources,
            "mindroom-worker-abc",
            timeout_seconds=0.01,
        )


def test_kubernetes_worker_health_read_allows_a_slower_handshake_on_each_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first try gives up connecting after 0.5 s; later ones wait longer, so a 0.8 s handshake still answers."""
    backend, _apps_api, _core_api = _backend()
    connect_timeouts: list[float] = []
    handshake_seconds = [0.8]

    class _SlowHandshakeClient:
        def __init__(self, *, timeout: float | httpx.Timeout) -> None:
            self.timeout = httpx.Timeout(timeout)

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get(self, _url: str, *, timeout: httpx.Timeout | None = None) -> httpx.Response:
            connect = (timeout or self.timeout).connect
            assert connect is not None
            connect_timeouts.append(connect)
            if connect < handshake_seconds[0]:
                message = "handshake timed out"
                raise httpx.ConnectTimeout(message)
            return httpx.Response(200, json={"status": "ok"})

    monkeypatch.setattr(httpx, "Client", _SlowHandshakeClient)
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)
    read_health = kubernetes_resources_module.KubernetesResourceManager.read_worker_health

    assert read_health(backend._resources, "mindroom-worker-abc", timeout_seconds=60.0).status_code == 200
    assert connect_timeouts == [0.5, 1.0]

    # The handshake never gets longer than a whole answer may take, as before.
    connect_timeouts.clear()
    handshake_seconds[0] = 5.0
    assert read_health(backend._resources, "mindroom-worker-abc", timeout_seconds=60.0).status_code == 200
    assert connect_timeouts == [0.5, 1.0, 2.0, 4.0, 5.0]


@pytest.mark.parametrize(
    ("budget_seconds", "handshake_seconds", "expected_connect_timeouts"),
    [
        # A budget shorter than the first step: the attempt gets what there is.
        (0.4, 0.35, [0.4]),
        (6.0, 1.8, [0.5, 1.0, 2.0]),
        # An attempt never gets more than the time that is left.
        (7.0, 2.5, [0.5, 1.0, 2.0, pytest.approx(2.9)]),
    ],
    ids=["short-budget", "escalated", "capped-by-time-left"],
)
def test_kubernetes_worker_health_read_gives_each_attempt_its_step_or_the_time_left(
    monkeypatch: pytest.MonkeyPatch,
    budget_seconds: float,
    handshake_seconds: float,
    expected_connect_timeouts: list[float],
) -> None:
    """Each try may take its step, which doubles, or the time that is left when that is less."""
    backend, _apps_api, _core_api = _backend()
    clock = _ControlledMonotonicClock()
    connect_timeouts: list[float] = []

    class _SlowHandshakeClient:
        def __init__(self, *, timeout: float | httpx.Timeout) -> None:
            self.timeout = httpx.Timeout(timeout)

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get(self, _url: str, *, timeout: httpx.Timeout | None = None) -> httpx.Response:
            timeout = timeout or self.timeout
            connect = timeout.connect
            assert connect is not None
            # No part of a try may take longer than the read has left.
            time_left = budget_seconds - clock.monotonic()
            assert max(connect, timeout.read or 0.0, timeout.write or 0.0, timeout.pool or 0.0) <= time_left + 1e-9
            connect_timeouts.append(connect)
            clock.advance_to(clock.monotonic() + min(connect, handshake_seconds))
            if connect < handshake_seconds:
                message = "handshake timed out"
                raise httpx.ConnectTimeout(message)
            return httpx.Response(200, json={"status": "ok"})

    monkeypatch.setattr(httpx, "Client", _SlowHandshakeClient)
    monkeypatch.setattr(
        kubernetes_resources_module,
        "time",
        SimpleNamespace(time=clock.monotonic, sleep=lambda seconds: clock.advance_to(clock.monotonic() + seconds)),
    )

    response = kubernetes_resources_module.KubernetesResourceManager.read_worker_health(
        backend._resources,
        "mindroom-worker-abc",
        timeout_seconds=budget_seconds,
    )

    assert response.status_code == 200
    assert connect_timeouts == expected_connect_timeouts
    assert clock.monotonic() <= budget_seconds


def _health_read_on_a_clock(
    monkeypatch: pytest.MonkeyPatch,
    answer: Callable[[float], httpx.Response | httpx.HTTPError],
    *,
    sleep_overshoot_seconds: float = 0.0,
) -> tuple[_ControlledMonotonicClock, list[float]]:
    """Answer each health-check try at once with ``answer(now)``, on a clock that only sleeps advance."""
    clock = _ControlledMonotonicClock()
    attempts: list[float] = []

    class _InstantClient:
        def __init__(self, *, timeout: float | httpx.Timeout) -> None:
            self.timeout = httpx.Timeout(timeout)

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get(self, _url: str, *, timeout: httpx.Timeout | None = None) -> httpx.Response:
            timeout = timeout or self.timeout
            # A socket refuses a timeout that is not positive.
            assert min(timeout.connect or 0.0, timeout.read or 0.0, timeout.write or 0.0, timeout.pool or 0.0) > 0
            attempts.append(clock.monotonic())
            answered = answer(clock.monotonic())
            if isinstance(answered, httpx.HTTPError):
                raise answered
            return answered

    def sleep(seconds: float) -> None:
        clock.advance_to(clock.monotonic() + seconds + sleep_overshoot_seconds)

    monkeypatch.setattr(httpx, "Client", _InstantClient)
    monkeypatch.setattr(kubernetes_resources_module, "time", SimpleNamespace(time=clock.monotonic, sleep=sleep))
    return clock, attempts


def test_kubernetes_worker_health_read_retries_fast_failures_until_its_budget_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A Service that refuses or answers 503 at once is asked again for the whole budget, not for a few tries."""
    backend, _apps_api, _core_api = _backend()

    def answer(now: float) -> httpx.Response | httpx.HTTPError:
        if now >= 1.95:
            return httpx.Response(200, json={"status": "ok"})
        return httpx.ConnectError("connection refused") if int(now * 10) % 2 else httpx.Response(503)

    clock, attempts = _health_read_on_a_clock(monkeypatch, answer)

    response = kubernetes_resources_module.KubernetesResourceManager.read_worker_health(
        backend._resources,
        "mindroom-worker-abc",
        timeout_seconds=5.0,
    )

    assert response.status_code == 200
    assert clock.monotonic() == pytest.approx(2.0)
    assert len(attempts) == 11


def test_kubernetes_worker_health_read_fails_cleanly_when_a_pause_outlasts_its_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read whose time ran out while it paused fails as a timeout, without one more try on less than no time."""
    backend, _apps_api, _core_api = _backend()
    # A primary that stalls sleeps far longer than it asked to.
    clock, attempts = _health_read_on_a_clock(
        monkeypatch,
        lambda _now: httpx.ConnectError("connection refused"),
        sleep_overshoot_seconds=0.9,
    )

    with pytest.raises(WorkerStartTimeoutError, match="did not answer its health check"):
        kubernetes_resources_module.KubernetesResourceManager.read_worker_health(
            backend._resources,
            "mindroom-worker-abc",
            timeout_seconds=1.0,
        )

    assert attempts == [0.0]
    assert clock.monotonic() >= 1.0


def test_kubernetes_worker_health_read_fails_when_its_budget_ends(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker that never completes a handshake fails the read at its budget, not one whole attempt later."""
    backend, _apps_api, _core_api = _backend()
    clock = _ControlledMonotonicClock()

    class _NeverConnectsClient:
        def __init__(self, *, timeout: float | httpx.Timeout) -> None:
            self.timeout = httpx.Timeout(timeout)

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def get(self, _url: str, *, timeout: httpx.Timeout | None = None) -> httpx.Response:
            connect = (timeout or self.timeout).connect
            assert connect is not None
            clock.advance_to(clock.monotonic() + connect)
            message = "handshake timed out"
            raise httpx.ConnectTimeout(message)

    monkeypatch.setattr(httpx, "Client", _NeverConnectsClient)
    monkeypatch.setattr(
        kubernetes_resources_module,
        "time",
        SimpleNamespace(time=clock.monotonic, sleep=lambda seconds: clock.advance_to(clock.monotonic() + seconds)),
    )

    with pytest.raises(WorkerStartTimeoutError, match="did not answer its health check within 6s"):
        kubernetes_resources_module.KubernetesResourceManager.read_worker_health(
            backend._resources,
            "mindroom-worker-abc",
            timeout_seconds=6.0,
        )

    assert clock.monotonic() == pytest.approx(6.0)


def _answer_worker_setup(backend: _KubernetesWorkerBackend, setup: Callable[[], str | None]) -> None:
    """Answer each health read with a ready worker whose eager setup is in the state ``setup()`` returns."""

    def _read(_self: object, _worker_id: str, *, timeout_seconds: float) -> httpx.Response:
        assert timeout_seconds > 0
        state = setup()
        payload = {"status": "ok", "mindroom_version": "test", "worker_protocol": WORKER_PROTOCOL_VERSION}
        return httpx.Response(200, json=payload if state is None else {**payload, "setup": state})

    backend._resources.read_worker_health = MethodType(_read, backend._resources)


def _run_on_one_clock(
    monkeypatch: pytest.MonkeyPatch,
    *,
    wall_starts_at: float | None = None,
) -> _ControlledMonotonicClock:
    """Make the setup wait and its progress reports read one clock, which a sleep advances at once.

    With ``wall_starts_at``, the backend's wall clock reads that time plus what the clock advanced.
    """
    clock = _ControlledMonotonicClock()
    monkeypatch.setattr(progress_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(
        kubernetes_backend_module,
        "time",
        SimpleNamespace(
            time=time.time if wall_starts_at is None else lambda: wall_starts_at + clock.monotonic(),
            monotonic=clock.monotonic,
            sleep=lambda seconds: clock.advance_to(clock.monotonic() + seconds),
        ),
    )
    return clock


def test_kubernetes_backend_waits_for_a_slow_worker_setup_as_progress_and_never_fails_the_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A setup far longer than the ready timeout is reported as ``preparing``, and the worker stays ready."""
    backend, _apps_api, _core_api = _backend()
    clock = _run_on_one_clock(monkeypatch)
    # Slower than the 5 s ready timeout of this backend and the 60 s default: a burst of 32 workers took 70 to 88 s.
    _answer_worker_setup(backend, lambda: "preparing" if clock.monotonic() < 88.0 else "ready")
    events: list[WorkerReadyProgress] = []

    with capture_logs() as logs:
        handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0, progress_sink=events.append)

    assert handle.status == "ready"
    assert handle.failure_count == 0
    (cold_start,) = _cold_start_records(logs)
    # The record tells the wait for the worker's answer from the wait for its setup.
    assert cold_start["healthy_ms"] < 1000.0
    assert cold_start["wait_ms"] >= 88000.0
    phases = [event.phase for event in events]
    assert phases[0] == "cold_start"
    assert phases[-1] == "ready"
    assert set(phases[1:-1]) == {"preparing"}
    assert len(phases[1:-1]) == 17
    assert events[-1].elapsed_seconds >= 88.0
    assert backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=11.0).status == "ready"


@pytest.mark.parametrize("setup", ["preparing", "failed", None], ids=["never-finishes", "failed", "not-reported"])
def test_kubernetes_backend_runs_the_call_whatever_the_worker_setup_does(
    monkeypatch: pytest.MonkeyPatch,
    setup: str | None,
) -> None:
    """A setup that outlasts its budget or fails, or a worker reporting none, leaves a ready worker for the call."""
    backend, _apps_api, _core_api = _backend()
    clock = _run_on_one_clock(monkeypatch)
    _answer_worker_setup(backend, lambda: setup)

    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert handle.status == "ready"
    assert handle.failure_count == 0
    # Only a setup that keeps running is waited for, and only for the setup budget.
    assert clock.monotonic() == pytest.approx(180.0 if setup == "preparing" else 0.0)


def test_kubernetes_backend_ends_the_wait_for_a_worker_setup_with_its_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """The last sleep and the last health read of the wait both end when the setup budget does."""
    backend, _apps_api, _core_api = _backend()
    backend.config = replace(backend.config, setup_timeout_seconds=2.5)
    clock = _run_on_one_clock(monkeypatch)
    reads: list[tuple[float, float]] = []

    def _read(_self: object, _worker_id: str, *, timeout_seconds: float) -> httpx.Response:
        if reads:
            # A worker that is busy preparing answers slowly.
            clock.advance_to(clock.monotonic() + min(timeout_seconds, 0.4))
        reads.append((clock.monotonic(), timeout_seconds))
        payload = {"status": "ok", "mindroom_version": "test", "worker_protocol": WORKER_PROTOCOL_VERSION}
        return httpx.Response(200, json={**payload, "setup": "preparing"})

    backend._resources.read_worker_health = MethodType(_read, backend._resources)

    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert handle.status == "ready"
    assert clock.monotonic() == pytest.approx(2.5)
    # The first read is the ready check; each later one answered within the budget.
    assert [answered_at for answered_at, _timeout in reads[1:]] == [pytest.approx(1.4), pytest.approx(2.5)]
    assert [timeout for _answered_at, timeout in reads[1:]] == [pytest.approx(1.5), pytest.approx(0.1)]


def test_kubernetes_backend_does_not_wait_for_the_setup_when_the_caller_only_shows_the_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opening a Computer needs a worker that answers, not its tool runtime, so it goes on at once, as before."""
    backend, _apps_api, _core_api = _backend()
    clock = _run_on_one_clock(monkeypatch)
    _answer_worker_setup(backend, lambda: "preparing")
    events: list[WorkerReadyProgress] = []
    spec = replace(_spec(_TEST_SCOPED_WORKER_KEY_A), wait_for_setup=False)

    handle = backend.ensure_worker(spec, now=10.0, progress_sink=events.append)

    assert handle.status == "ready"
    assert clock.monotonic() == 0.0
    assert "preparing" not in [event.phase for event in events]


@pytest.mark.parametrize("streamed", [True, False])
def test_kubernetes_backend_starts_a_streamed_command_once_its_cold_worker_answers(
    monkeypatch: pytest.MonkeyPatch,
    streamed: bool,
) -> None:
    """The runner launches a streamed command itself, so ``workers run`` does not wait for the setup other calls use."""
    backend, _apps_api, _core_api = _backend()
    clock = _run_on_one_clock(monkeypatch)
    _answer_worker_setup(backend, lambda: "preparing")
    identity = ToolExecutionIdentity(
        channel="matrix",
        agent_name="code",
        requester_id="@alice:example.org",
        room_id="!room:example.org",
        thread_id=None,
        resolved_thread_id=None,
        session_id="session-1",
    )
    target = resolve_worker_target("user", "code", execution_identity=identity, tenant_id=None, account_id=None)
    loop = asyncio.new_event_loop()

    try:
        with call_progress_sink_scope(None, stream=CallOutputStream(loop) if streamed else None):
            _route, handle = sandbox_proxy_module.worker_route(
                runtime_paths=backend.runtime_paths,
                runtime_config=None,
                tool_name="shell",
                function_name="run_shell_command",
                worker_target=target,
                worker_manager=backend,
                base_dir=None,
            )
    finally:
        loop.close()

    assert handle is not None
    assert handle.status == "ready"
    assert clock.monotonic() == pytest.approx(0.0 if streamed else 180.0)


def test_kubernetes_backend_lets_a_caller_that_only_shows_a_worker_pass_a_tool_caller_waiting_for_its_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The setup wait holds no lock: a viewer goes on once the worker answers, and every tool caller still waits."""
    backend, _apps_api, _core_api = _backend()
    monkeypatch.setattr(kubernetes_backend_module, "_SETUP_POLL_INTERVAL_SECONDS", 0.01)
    waiting, finished = threading.Event(), threading.Event()
    reads: list[str] = []

    def setup() -> str:
        reads.append("ready" if finished.is_set() else "preparing")
        if len(reads) > 1:  # The first read is the ready check; each later one is a tool caller's setup wait.
            waiting.set()
        return reads[-1]

    _answer_worker_setup(backend, setup)
    spec = _spec(_TEST_SCOPED_WORKER_KEY_A)

    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            tool_call = pool.submit(backend.ensure_worker, spec, now=10.0)
            assert waiting.wait(10)
            viewer = pool.submit(backend.ensure_worker, replace(spec, wait_for_setup=False), now=11.0)
            assert viewer.result(timeout=3).status == "ready"
            later_tool_call = pool.submit(backend.ensure_worker, spec, now=12.0)
            time.sleep(0.2)
            assert not tool_call.done()
            assert not later_tool_call.done()
        finally:
            finished.set()
        assert tool_call.result(timeout=10).status == "ready"
        assert later_tool_call.result(timeout=10).status == "ready"
    # The later tool caller waited behind the first one's wait, without reading the worker's health once more.
    assert reads.count("ready") == 1


def test_kubernetes_idle_cleanup_leaves_a_worker_whose_tool_caller_waits_for_its_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A setup that outlasts the idle timeout is use, and the worker's idle time starts when its caller gets it."""
    backend, _apps_api, _core_api = _backend(idle_timeout_seconds=60.0)
    clock = _run_on_one_clock(monkeypatch, wall_starts_at=10.0)
    cleaned_during_the_wait: list[list[str]] = []

    def setup() -> str:
        if clock.monotonic() >= 90.0:
            return "ready"
        if clock.monotonic() >= 70.0 and not cleaned_during_the_wait:
            # Idle cleanup runs 70 s after the worker started, which is longer than the idle timeout.
            cleaned = backend.cleanup_idle_workers(now=10.0 + clock.monotonic())
            cleaned_during_the_wait.append([handle.worker_key for handle in cleaned])
        return "preparing"

    _answer_worker_setup(backend, setup)

    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert cleaned_during_the_wait == [[]]
    assert handle.status == "ready"
    assert handle.last_used_at == pytest.approx(100.0)
    assert [worker.status for worker in backend.list_workers(now=100.0)] == ["ready"]
    # The worker is idle 60 s after the wait handed it to its caller, not 60 s after it started.
    assert backend.cleanup_idle_workers(now=159.0) == []
    assert [worker.worker_key for worker in backend.cleanup_idle_workers(now=161.0)] == [_TEST_SCOPED_WORKER_KEY_A]


def test_kubernetes_backend_records_a_worker_as_used_at_the_time_its_setup_wait_hands_it_over(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker's idle time starts when its caller gets it, however long the start before the wait took."""
    backend, _apps_api, _core_api = _backend()
    clock = _run_on_one_clock(monkeypatch, wall_starts_at=10.0)
    _answer_worker_setup(backend, lambda: "ready" if clock.monotonic() >= 50.0 else "preparing")
    apply_service = backend._resources.apply_service

    def slow_apply_service(*args: object, **kwargs: object) -> object:
        clock.advance_to(clock.monotonic() + 30.0)
        return apply_service(*args, **kwargs)

    backend._resources.apply_service = slow_apply_service

    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A))

    # The start took 30 s and the setup wait 20 s more.
    assert handle.last_used_at == pytest.approx(60.0)
    assert [worker.last_used_at for worker in backend.list_workers(now=60.0)] == [pytest.approx(60.0)]


def test_kubernetes_backend_keeps_a_later_use_of_a_worker_when_its_setup_wait_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The end of a setup wait never moves a worker's last use back, as behind a use a viewer recorded meanwhile."""
    backend, _apps_api, _core_api = _backend()
    clock = _run_on_one_clock(monkeypatch, wall_starts_at=10.0)
    spec = _spec(_TEST_SCOPED_WORKER_KEY_A)
    viewed: list[float] = []

    def setup() -> str:
        if clock.monotonic() >= 5.0:
            return "ready"
        if clock.monotonic() >= 2.0 and not viewed:
            # The wait ends at 15.0 on the backend's clock; the viewer's clock is ahead of it.
            viewed.append(20.0)
            assert backend.ensure_worker(replace(spec, wait_for_setup=False), now=20.0).last_used_at == 20.0
        return "preparing"

    _answer_worker_setup(backend, setup)

    handle = backend.ensure_worker(spec)

    assert viewed == [20.0]
    assert handle.last_used_at == 20.0
    assert [worker.last_used_at for worker in backend.list_workers(now=20.0)] == [20.0]


@pytest.mark.parametrize("failure", ["refused", "unreachable", "backend"])
def test_kubernetes_backend_returns_the_ready_worker_when_recording_its_use_after_the_setup_wait_fails(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure: str,
) -> None:
    """Recording the use is an extra; whatever keeps it from being written, the caller gets the ready worker."""
    import urllib3  # noqa: PLC0415

    backend, apps_api, _core_api = _backend()
    clock = _run_on_one_clock(monkeypatch, wall_starts_at=10.0)
    _answer_worker_setup(backend, lambda: "ready" if clock.monotonic() >= 3.0 else "preparing")
    patch_deployment = apps_api.patch_namespaced_deployment
    errors: dict[str, Exception] = {
        "refused": _FakeApiError(503),
        # What the client raises when it cannot reach the API server at all.
        "unreachable": urllib3.exceptions.MaxRetryError(None, "/apis/apps/v1", OSError("Connection refused")),
        "backend": WorkerBackendError("The cluster answered with something this backend cannot use."),
    }

    def unavailable_after_the_wait(*args: object, **kwargs: object) -> object:
        if clock.monotonic() >= 3.0:
            raise errors[failure]
        return patch_deployment(*args, **kwargs)

    apps_api.patch_namespaced_deployment = unavailable_after_the_wait

    with caplog.at_level("WARNING", logger=kubernetes_backend_module.__name__):
        handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A))

    assert handle.status == "ready"
    assert backend._setup_waits == {}
    assert ["was not recorded as used after its setup" in message for message in caplog.messages] == [True]


def test_kubernetes_cleanup_ends_a_named_worker_at_its_maximum_age_while_a_tool_caller_waits_for_its_setup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A caller that waits for the setup uses the worker, which spares it the idle timeout and not its maximum age."""
    backend, _apps_api, _core_api = _named_backend(
        tmp_path,
        named_worker_idle_timeout_seconds=20.0,
        named_worker_max_age_seconds=50.0,
    )
    clock = _run_on_one_clock(monkeypatch, wall_starts_at=10.0)
    spec = _named_spec()
    cleaned: dict[float, list[str]] = {}

    def setup() -> str:
        if clock.monotonic() >= 70.0:
            return "ready"
        for at in (30.0, 60.0):
            if clock.monotonic() >= at and at not in cleaned:
                handles = backend.cleanup_idle_workers(now=10.0 + clock.monotonic())
                cleaned[at] = [handle.worker_key for handle in handles]
        return "preparing"

    _answer_worker_setup(backend, setup)

    backend.ensure_worker(spec, now=10.0)

    # After 30 s the worker is past its idle timeout only; after 60 s it is past its maximum age.
    assert cleaned == {30.0: [], 60.0: [spec.worker_key]}


def test_kubernetes_backend_publishes_and_forgets_a_setup_wait_under_the_workers_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A start publishes its wait under the worker's lock, so a wait that ends there never forgets a newer start's."""
    backend, _apps_api, _core_api = _backend()
    clock = _run_on_one_clock(monkeypatch)
    changes: list[tuple[str, bool]] = []

    class _RecordedWaits(dict[str, object]):
        def __setitem__(self, key: str, value: object) -> None:
            changes.append(("published", backend._worker_locks.for_key(key).locked()))
            super().__setitem__(key, value)

        def __delitem__(self, key: str) -> None:
            changes.append(("forgotten", backend._worker_locks.for_key(key).locked()))
            super().__delitem__(key)

    backend._setup_waits = _RecordedWaits()
    _answer_worker_setup(backend, lambda: "ready" if clock.monotonic() >= 3.0 else "preparing")

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert changes == [("published", True), ("forgotten", True)]


@pytest.mark.parametrize("newer_start", [False, True])
def test_kubernetes_backend_forgets_a_setup_wait_that_ended_but_not_the_wait_of_a_newer_start(
    monkeypatch: pytest.MonkeyPatch,
    newer_start: bool,
) -> None:
    """A wait that ended is no longer use; a start of the same worker that began meanwhile keeps its own wait."""
    backend, _apps_api, _core_api = _backend()
    clock = _run_on_one_clock(monkeypatch)
    newer_wait = (threading.Lock(), [])

    def setup() -> str:
        if clock.monotonic() >= 3.0:
            return "ready"
        if newer_start and clock.monotonic() > 0.0:
            backend._setup_waits[_TEST_SCOPED_WORKER_KEY_A] = newer_wait
        return "preparing"

    _answer_worker_setup(backend, setup)

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert backend._setup_waits == ({_TEST_SCOPED_WORKER_KEY_A: newer_wait} if newer_start else {})


def test_kubernetes_backend_ends_the_report_of_a_start_whose_setup_wait_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whatever ends the setup wait, the start is reported and logged as over, and the wait is no longer use."""
    backend, _apps_api, _core_api = _backend()
    _run_on_one_clock(monkeypatch)
    reads: list[float] = []

    def _read(_self: object, _worker_id: str, *, timeout_seconds: float) -> httpx.Response:
        reads.append(timeout_seconds)
        if len(reads) > 1:
            msg = "The health read broke."
            raise RuntimeError(msg)
        payload = {"status": "ok", "mindroom_version": "test", "worker_protocol": WORKER_PROTOCOL_VERSION}
        return httpx.Response(200, json={**payload, "setup": "preparing"})

    backend._resources.read_worker_health = MethodType(_read, backend._resources)

    with capture_logs() as logs, pytest.raises(RuntimeError, match="The health read broke"):
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    assert len(_cold_start_records(logs)) == 1
    assert backend._setup_waits == {}


def test_kubernetes_backend_reuses_a_ready_worker_whether_or_not_its_caller_waits_for_the_setup() -> None:
    """Whether a caller waits for the setup says nothing about the worker, so it never makes a ready worker stale."""
    backend, apps_api, _core_api = _backend()
    spec = _spec(_TEST_SCOPED_WORKER_KEY_A)
    backend.ensure_worker(spec, now=10.0)
    reads_after_ensure = len(apps_api.read_names)

    handle = backend.ensure_worker(replace(spec, wait_for_setup=False), now=11.0)

    assert handle.status == "ready"
    assert replace(spec, wait_for_setup=False) == spec
    assert len(apps_api.read_names) == reads_after_ensure


def test_kubernetes_backend_marks_a_worker_healthy_when_it_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    """``healthy_ms`` ends with the worker's answer, not with what the primary records about the worker afterwards."""
    backend, _apps_api, _core_api = _backend()
    clock = _run_on_one_clock(monkeypatch)
    answered_at: list[float] = []

    def setup() -> str:
        answered_at.append(clock.monotonic())
        return "ready"

    _answer_worker_setup(backend, setup)
    patch_deployment = backend._resources.patch_deployment

    def slow_patch_deployment(*args: object, **kwargs: object) -> object:
        clock.advance_to(clock.monotonic() + 5.0)
        return patch_deployment(*args, **kwargs)

    backend._resources.patch_deployment = slow_patch_deployment

    with capture_logs() as logs:
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    (cold_start,) = _cold_start_records(logs)
    assert cold_start["healthy_ms"] == pytest.approx(answered_at[0] * 1000.0)
    assert cold_start["wait_ms"] >= cold_start["healthy_ms"] + 5000.0


def test_kubernetes_backend_reads_the_setup_timeout() -> None:
    """The setup budget defaults to 180 s and follows ``MINDROOM_KUBERNETES_WORKER_SETUP_TIMEOUT_SECONDS``."""
    base_env = {
        "MINDROOM_KUBERNETES_WORKER_IMAGE": "ghcr.io/mindroom-ai/mindroom:latest",
        "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME": "mindroom-storage",
    }

    def config(env: dict[str, str]) -> KubernetesWorkerBackendConfig:
        runtime_paths = resolve_primary_runtime_paths(
            config_path=Path("config.yaml"),
            storage_path=_default_storage_root(),
            process_env={**base_env, **env},
        )
        return KubernetesWorkerBackendConfig.from_runtime(runtime_paths)

    assert config({}).setup_timeout_seconds == 180.0
    assert config({"MINDROOM_KUBERNETES_WORKER_SETUP_TIMEOUT_SECONDS": "45"}).setup_timeout_seconds == 45.0


def _manifest_and_template_hash(backend: _KubernetesWorkerBackend, apps_api: _FakeAppsApi) -> tuple[dict, str]:
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    state_root = backend.storage_root / str(handle.debug_metadata["state_subpath"])
    manifest = json.loads(sandbox_startup_manifest_path(state_root).read_text(encoding="utf-8"))
    annotations = apps_api.created_bodies[0]["spec"]["template"]["metadata"]["annotations"]
    return manifest, annotations[_ANNOTATION_STARTUP_MANIFEST_HASH]


def test_kubernetes_startup_manifest_and_template_ignore_plugins_that_do_not_opt_in() -> None:
    """Adding or disabling a plugin that is imported per call changes no worker's template, as before."""
    storage_root = _default_storage_root()

    def backend_with(plugins: list[dict[str, object]]) -> tuple[_KubernetesWorkerBackend, _FakeAppsApi]:
        runtime_paths = resolve_primary_runtime_paths(config_path=Path("config.yaml"), storage_path=storage_root)
        backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths, applied_config=Config(plugins=plugins))
        return backend, apps_api

    without_plugins = _manifest_and_template_hash(*backend_with([]))
    with_plugins = _manifest_and_template_hash(
        *backend_with([{"path": "./plugins/enabled"}, {"path": "./plugins/disabled", "enabled": False}]),
    )

    assert with_plugins[0]["eager_setup_plugins"] == []
    assert with_plugins == without_plugins
    # A manifest written without the list, as the Docker backend writes it, leaves the worker preparing lazily.
    other_manifest = write_startup_manifest(
        Path(tempfile.mkdtemp()),
        backend_with([])[0].runtime_paths,
        public_runtime=True,
    )
    assert "eager_setup_plugins" not in json.loads(other_manifest.read_text(encoding="utf-8"))


def test_kubernetes_startup_manifest_lists_the_plugins_that_opt_in() -> None:
    """Only the plugins the primary found to set ``worker_preload`` reach a worker's manifest."""
    backend, apps_api, _core_api = _backend()
    _BACKEND_LAUNCHES[backend] = replace(_launch_of(backend), worker_preload_plugins=("./plugins/opted",))

    manifest, _template_hash = _manifest_and_template_hash(backend, apps_api)

    assert manifest["eager_setup_plugins"] == ["./plugins/opted"]


def test_kubernetes_script_recovery_signature_ignores_the_setup_timeout() -> None:
    """A setting that only times the primary's wait never revokes the scripts an earlier release started."""
    backend, _apps_api, _core_api = _backend()
    signature = backend.script_recovery_signature()

    assert "setup_timeout_seconds" not in backend._script_recovery_payload()["config"]
    object.__setattr__(backend.config, "setup_timeout_seconds", 45.0)
    assert backend.script_recovery_signature() == signature


def test_kubernetes_backend_progress_respects_real_elapsed_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cold-start progress should fire on the 1.5s grace deadline even with 1.0s polling."""
    backend, _apps_api, _core_api = _backend()
    events: list[WorkerReadyProgress] = []
    cold_start_seen = threading.Event()
    ensure_worker_returned = threading.Event()
    first_poll_seen = threading.Event()
    clock = _ControlledMonotonicClock()
    handle: list[object] = []
    errors: list[BaseException] = []

    def sink(progress: WorkerReadyProgress) -> None:
        events.append(progress)
        if progress.phase == "cold_start":
            cold_start_seen.set()

    monkeypatch.setattr(progress_module, "time", SimpleNamespace(monotonic=clock.monotonic))
    monkeypatch.setattr(
        progress_module,
        "threading",
        SimpleNamespace(Condition=lambda: _ControlledCondition(clock), Thread=threading.Thread),
    )
    _install_real_elapsed_wait_for_ready(
        backend,
        ready_after_seconds=1.7,
        poll_interval_seconds=kubernetes_resources_module._READY_POLL_INTERVAL_SECONDS,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
        on_iteration=lambda _elapsed_seconds: first_poll_seen.set(),
    )

    def ensure_worker() -> None:
        try:
            handle.append(
                backend.ensure_worker(
                    _spec(_TEST_SCOPED_WORKER_KEY_A),
                    now=10.0,
                    progress_sink=sink,
                ),
            )
        except BaseException as exc:  # pragma: no cover - raised explicitly below
            errors.append(exc)
        finally:
            ensure_worker_returned.set()

    worker_thread = threading.Thread(target=ensure_worker)
    worker_thread.start()

    assert first_poll_seen.wait(timeout=1.0)
    clock.advance_to(1.0)
    assert not cold_start_seen.wait(timeout=0.1)
    assert not ensure_worker_returned.is_set()

    clock.advance_to(1.5)
    assert cold_start_seen.wait(timeout=1.0)
    assert not ensure_worker_returned.is_set()

    clock.advance_to(1.7)
    assert not ensure_worker_returned.is_set()

    clock.advance_to(2.0)
    worker_thread.join(timeout=1.0)
    assert ensure_worker_returned.is_set()

    if errors:
        raise errors[0]

    assert len(handle) == 1
    assert [event.phase for event in events] == ["cold_start", "ready"]
    assert 1.5 <= events[0].elapsed_seconds <= 1.7
    assert events[1].elapsed_seconds >= 2.0

    assert handle[0].worker_key == _TEST_SCOPED_WORKER_KEY_A


def test_kubernetes_backend_skips_progress_for_warm_worker() -> None:
    """Warm ready workers should stay silent even when a sink is provided."""
    backend, _apps_api, _core_api = _backend()
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    events: list[WorkerReadyProgress] = []

    backend.ensure_worker(
        _spec(_TEST_SCOPED_WORKER_KEY_A),
        now=11.0,
        progress_sink=events.append,
    )

    assert events == []


def _cold_start_records(logs: list[dict[str, object]]) -> list[dict[str, object]]:
    return [entry for entry in logs if entry["event"] == "worker_cold_start"]


def test_kubernetes_backend_logs_a_cold_start_and_nothing_for_a_warm_worker() -> None:
    """A call that waits for a worker to start logs one ``worker_cold_start``; a ready worker logs none."""
    backend, _apps_api, _core_api = _backend()

    with capture_logs() as cold_logs:
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    with capture_logs() as warm_logs:
        # The first call answers from the ready cache, the second reads the Deployment and finds it ready.
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=11.0)
        backend._invalidate_ready_worker(_TEST_SCOPED_WORKER_KEY_A)
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=12.0)

    [record] = _cold_start_records(cold_logs)
    assert record["log_level"] == "info"
    assert {key: record[key] for key in ("worker", "backend", "kind", "scope", "agent_name", "outcome")} == {
        "worker": worker_log_id(_TEST_SCOPED_WORKER_KEY_A),
        "backend": "kubernetes",
        "kind": "tool",
        "scope": "shared",
        "agent_name": "code",
        "outcome": "ready",
    }
    assert 0.0 <= record["pod_ready_ms"] <= record["wait_ms"]
    assert _cold_start_records(warm_logs) == []


def test_kubernetes_backend_logs_a_script_worker_cold_start_as_script() -> None:
    """A background script's run-pinned worker logs its start as ``script``."""
    backend, _apps_api, _core_api = _backend()
    base_worker_key = "v1:tenant-123:user_agent:@alice:example.org:code"
    worker_key = script_worker_key_for_run(base_worker_key, f"script-{'a' * 32}")

    with capture_logs() as logs:
        backend.ensure_worker(
            _spec(worker_key, private_agent_names=frozenset(), state_scope_worker_key=base_worker_key),
            now=10.0,
        )

    [record] = _cold_start_records(logs)
    assert (record["kind"], record["scope"], record["agent_name"]) == ("script", "user_agent", "code")
    assert record["worker"] == worker_log_id(worker_key)


def test_kubernetes_backend_logs_a_subagent_worker_cold_start_as_subagent() -> None:
    """A subagent's own worker logs its start as ``subagent`` with its normal worker's scope and agent."""
    backend, _apps_api, _core_api = _backend()
    worker_key = subagent_worker_key(_TEST_SCOPED_WORKER_KEY_A, "c" * 32)

    with capture_logs() as logs:
        backend.ensure_worker(_spec(worker_key, state_scope_worker_key=_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    [record] = _cold_start_records(logs)
    assert (record["kind"], record["scope"], record["agent_name"]) == ("subagent", "shared", "code")
    assert record["worker"] == worker_log_id(worker_key)


@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (WorkerStartTimeoutError("Kubernetes worker did not become ready within 5s."), "timeout"),
        (WorkerBackendError("Kubernetes worker deployment disappeared during startup."), "error"),
    ],
)
def test_kubernetes_backend_logs_the_outcome_of_a_failed_cold_start(error: WorkerBackendError, outcome: str) -> None:
    """A start that never became ready logs whether it timed out or failed."""
    backend, _apps_api, _core_api = _backend()

    def _fail(*_args: object, **_kwargs: object) -> object:
        raise error

    backend._resources.wait_for_ready = _fail

    with capture_logs() as logs, pytest.raises(WorkerBackendError, match=str(error)):
        backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    [record] = _cold_start_records(logs)
    assert record["outcome"] == outcome
    assert record["wait_ms"] >= 0.0
    assert "pod_ready_ms" not in record


def test_kubernetes_worker_readiness_timeouts_are_start_timeouts(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker that never turns ready or never answers its health check fails with a start timeout."""
    backend, apps_api, _core_api = _backend()
    assert script_check_launch_timeout_seconds(backend) == 60.0 + 2.0 * backend.config.ready_timeout_seconds
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    worker_id = backend._worker_id(_TEST_SCOPED_WORKER_KEY_A)
    monkeypatch.setattr(kubernetes_resources_module, "_READY_POLL_INTERVAL_SECONDS", 0.0)
    apps_api.deployments[worker_id].status.ready_replicas = 0

    with pytest.raises(WorkerStartTimeoutError, match="did not become ready"):
        backend._resources.wait_for_ready(
            worker_id,
            timeout_seconds=0.0,
            deployment_ready_fn=backend._deployment_ready,
        )


def test_kubernetes_backend_reports_progress_for_recreated_ready_deployment(tmp_path: Path) -> None:
    """Recreating a ready deployment should emit cold-start progress for the real startup lifecycle."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    initial_snapshot = deepcopy(_TEST_TOOL_VALIDATION_SNAPSHOT)
    updated_snapshot = deepcopy(_TEST_TOOL_VALIDATION_SNAPSHOT)
    updated_snapshot["search"] = {
        "config_fields": ["engine"],
        "agent_override_fields": [],
        "authored_override_validator": "default",
        "runtime_loadable": True,
    }
    backend, apps_api, core_api = _backend(
        runtime_paths=runtime_paths,
        tool_validation_snapshot=initial_snapshot,
    )
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    updated_backend, _, _ = _backend(
        runtime_paths=runtime_paths,
        tool_validation_snapshot=updated_snapshot,
    )
    updated_backend._resources.apps_api = apps_api
    updated_backend._resources.core_api = core_api
    updated_backend._resources.api_exception_cls = _FakeApiError
    _install_real_elapsed_wait_for_ready(updated_backend, ready_after_seconds=1.6)

    events: list[WorkerReadyProgress] = []
    updated_backend.ensure_worker(
        _spec(_TEST_SCOPED_WORKER_KEY_A),
        now=11.0,
        progress_sink=events.append,
    )

    assert [event.phase for event in events] == ["cold_start", "ready"]


def test_kubernetes_backend_recreated_ready_deployment_refreshes_startup_metadata(tmp_path: Path) -> None:
    """Recreating a ready deployment should refresh startup metadata instead of reusing stale values."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    initial_snapshot = deepcopy(_TEST_TOOL_VALIDATION_SNAPSHOT)
    updated_snapshot = deepcopy(_TEST_TOOL_VALIDATION_SNAPSHOT)
    updated_snapshot["search"] = {
        "config_fields": ["engine"],
        "agent_override_fields": [],
        "authored_override_validator": "default",
        "runtime_loadable": True,
    }
    backend, apps_api, core_api = _backend(
        runtime_paths=runtime_paths,
        tool_validation_snapshot=initial_snapshot,
    )
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    updated_backend, _, _ = _backend(
        runtime_paths=runtime_paths,
        tool_validation_snapshot=updated_snapshot,
    )
    updated_backend._resources.apps_api = apps_api
    updated_backend._resources.core_api = core_api
    updated_backend._resources.api_exception_cls = _FakeApiError
    _install_real_elapsed_wait_for_ready(updated_backend, ready_after_seconds=1.6)

    handle = updated_backend.ensure_worker(
        _spec(_TEST_SCOPED_WORKER_KEY_A),
        now=11.0,
    )

    assert handle.last_started_at == 11.0
    assert handle.startup_count == 2


def test_kubernetes_backend_recreate_metadata_patch_failure_is_normalized(tmp_path: Path) -> None:
    """Recreate metadata patch failures should still record failed startup state and raise WorkerBackendError."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    initial_snapshot = deepcopy(_TEST_TOOL_VALIDATION_SNAPSHOT)
    updated_snapshot = deepcopy(_TEST_TOOL_VALIDATION_SNAPSHOT)
    updated_snapshot["search"] = {
        "config_fields": ["engine"],
        "agent_override_fields": [],
        "authored_override_validator": "default",
        "runtime_loadable": True,
    }
    backend, apps_api, core_api = _backend(
        runtime_paths=runtime_paths,
        tool_validation_snapshot=initial_snapshot,
    )
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    updated_backend, _, _ = _backend(
        runtime_paths=runtime_paths,
        tool_validation_snapshot=updated_snapshot,
    )
    updated_backend._resources.apps_api = apps_api
    updated_backend._resources.core_api = core_api
    updated_backend._resources.api_exception_cls = _FakeApiError

    original_patch_deployment = updated_backend._resources.patch_deployment
    first_patch_attempt = True

    def patch_deployment_with_failure(
        deployment_name: str,
        *,
        replicas: int | None = None,
        annotations: dict[str, str] | None = None,
    ) -> None:
        nonlocal first_patch_attempt
        if first_patch_attempt:
            first_patch_attempt = False
            msg = "refresh metadata failed"
            raise RuntimeError(msg)
        original_patch_deployment(
            deployment_name,
            replicas=replicas,
            annotations=annotations,
        )

    updated_backend._resources.patch_deployment = patch_deployment_with_failure

    events: list[WorkerReadyProgress] = []
    with pytest.raises(WorkerBackendError, match="refresh metadata failed"):
        updated_backend.ensure_worker(
            _spec(_TEST_SCOPED_WORKER_KEY_A),
            now=11.0,
            progress_sink=events.append,
        )

    worker_id = next(iter(apps_api.deployments))
    deployment = apps_api.deployments[worker_id]
    assert deployment.metadata.annotations["mindroom.ai/worker-status"] == "failed"
    assert deployment.metadata.annotations["mindroom.ai/failure-reason"] == "refresh metadata failed"
    assert deployment.metadata.annotations["mindroom.ai/startup-count"] == "2"
    assert deployment.metadata.annotations["mindroom.ai/last-started-at"] == "11.0"
    assert [event.phase for event in events] == ["failed"]


def test_kubernetes_backend_ready_metadata_patch_failure_is_normalized(tmp_path: Path) -> None:
    """A failed ready-status patch should fail ensure_worker without tearing down a healthy worker."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    initial_snapshot = deepcopy(_TEST_TOOL_VALIDATION_SNAPSHOT)
    updated_snapshot = deepcopy(_TEST_TOOL_VALIDATION_SNAPSHOT)
    updated_snapshot["search"] = {
        "config_fields": ["engine"],
        "agent_override_fields": [],
        "authored_override_validator": "default",
        "runtime_loadable": True,
    }
    backend, apps_api, core_api = _backend(
        runtime_paths=runtime_paths,
        tool_validation_snapshot=initial_snapshot,
    )
    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    updated_backend, _, _ = _backend(
        runtime_paths=runtime_paths,
        tool_validation_snapshot=updated_snapshot,
    )
    updated_backend._resources.apps_api = apps_api
    updated_backend._resources.core_api = core_api
    updated_backend._resources.api_exception_cls = _FakeApiError
    _install_real_elapsed_wait_for_ready(updated_backend, ready_after_seconds=1.6)

    original_patch_deployment = updated_backend._resources.patch_deployment

    def patch_deployment_with_ready_failure(
        deployment_name: str,
        *,
        replicas: int | None = None,
        annotations: dict[str, str] | None = None,
    ) -> None:
        if annotations is not None and annotations.get("mindroom.ai/worker-status") == "ready":
            msg = "ready patch failed"
            raise RuntimeError(msg)
        original_patch_deployment(
            deployment_name,
            replicas=replicas,
            annotations=annotations,
        )

    updated_backend._resources.patch_deployment = patch_deployment_with_ready_failure

    events: list[WorkerReadyProgress] = []
    with pytest.raises(WorkerBackendError, match="ready patch failed"):
        updated_backend.ensure_worker(
            _spec(_TEST_SCOPED_WORKER_KEY_A),
            now=11.0,
            progress_sink=events.append,
        )

    worker_id = next(iter(apps_api.deployments))
    deployment = apps_api.deployments[worker_id]
    assert deployment.spec.replicas == 1
    assert worker_id in core_api.services
    assert deployment.metadata.annotations["mindroom.ai/worker-status"] != "failed"
    assert [event.phase for event in events] == ["cold_start", "failed"]


@pytest.mark.parametrize(
    ("failure_target", "error_message"),
    [
        ("apply_deployment", "deployment reconcile failed"),
        ("apply_service", "service apply failed"),
    ],
)
def test_kubernetes_backend_warm_reconcile_failures_are_non_destructive(
    tmp_path: Path,
    failure_target: str,
    error_message: str,
) -> None:
    """Warm reconcile failures should fail ensure_worker without tearing down the existing worker."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths, idle_timeout_seconds=600.0)
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)

    if failure_target == "apply_deployment":

        def apply_deployment_with_failure(**_kwargs: object) -> object:
            msg = error_message
            raise RuntimeError(msg)

        backend._resources.apply_deployment = apply_deployment_with_failure
    else:

        def apply_service_with_failure(worker_id: str, *, ssh: bool) -> None:
            _ = worker_id, ssh
            msg = error_message
            raise RuntimeError(msg)

        backend._resources.apply_service = apply_service_with_failure

    events: list[WorkerReadyProgress] = []
    with pytest.raises(WorkerBackendError, match=error_message):
        backend.ensure_worker(
            _spec(_TEST_SCOPED_WORKER_KEY_A),
            now=310.0,
            progress_sink=events.append,
        )

    deployment = apps_api.deployments[handle.worker_id]
    assert deployment.spec.replicas == 1
    assert handle.worker_id in core_api.services
    assert deployment.metadata.annotations["mindroom.ai/worker-status"] != "failed"
    assert [event.phase for event in events] == []


@pytest.mark.parametrize(
    ("failure_target", "error_message"),
    [
        ("apply_service", "service apply failed"),
        ("wait_for_ready", "worker never became ready"),
    ],
)
def test_kubernetes_backend_existing_starting_worker_failures_record_failure(
    tmp_path: Path,
    failure_target: str,
    error_message: str,
) -> None:
    """Existing starting workers should still be marked failed when recovery fails."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths, idle_timeout_seconds=600.0)
    handle = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    deployment = apps_api.deployments[handle.worker_id]
    deployment.metadata.annotations["mindroom.ai/worker-status"] = "starting"
    deployment.metadata.annotations.pop("mindroom.ai/failure-reason", None)
    deployment.status.ready_replicas = 0

    if failure_target == "apply_service":

        def apply_service_with_failure(worker_id: str, *, ssh: bool) -> None:
            _ = worker_id, ssh
            msg = error_message
            raise RuntimeError(msg)

        backend._resources.apply_service = apply_service_with_failure
    else:

        def wait_for_ready_with_failure(
            _worker_id: str,
            *,
            timeout_seconds: float,
            deployment_ready_fn: object,
            on_poll_tick: object | None = None,
        ) -> object:
            del timeout_seconds, deployment_ready_fn, on_poll_tick
            msg = error_message
            raise WorkerBackendError(msg)

        backend._resources.wait_for_ready = wait_for_ready_with_failure

    events: list[WorkerReadyProgress] = []
    with pytest.raises(WorkerBackendError, match=error_message):
        backend.ensure_worker(
            _spec(_TEST_SCOPED_WORKER_KEY_A),
            now=310.0,
            progress_sink=events.append,
        )

    deployment = apps_api.deployments[handle.worker_id]
    assert deployment.metadata.annotations["mindroom.ai/worker-status"] == "failed"
    assert deployment.metadata.annotations["mindroom.ai/failure-reason"] == error_message
    assert deployment.spec.replicas == 0
    assert handle.worker_id not in core_api.services
    assert handle.worker_id not in core_api.secrets
    assert events[-1].phase == "failed"


@pytest.mark.parametrize(
    ("failure_target", "error_message"),
    [
        ("sync_shared_credentials", "sync credentials failed"),
        ("apply_service", "service apply failed"),
    ],
)
def test_kubernetes_backend_prestartup_failures_are_normalized(
    tmp_path: Path,
    failure_target: str,
    error_message: str,
) -> None:
    """Fresh startup failures before readiness polling should still persist failed worker state."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)

    if failure_target == "sync_shared_credentials":
        failure_context = patch(
            "mindroom.workers.backends.kubernetes.sync_shared_credentials_to_worker",
            side_effect=RuntimeError(error_message),
        )
    else:

        def apply_service_with_failure(worker_id: str, *, ssh: bool) -> None:
            _ = worker_id, ssh
            msg = error_message
            raise RuntimeError(msg)

        backend._resources.apply_service = apply_service_with_failure
        failure_context = nullcontext()

    events: list[WorkerReadyProgress] = []
    with failure_context, pytest.raises(WorkerBackendError, match=error_message):
        backend.ensure_worker(
            _spec(_TEST_SCOPED_WORKER_KEY_A),
            now=10.0,
            progress_sink=events.append,
        )

    worker_id = backend._worker_id(_TEST_SCOPED_WORKER_KEY_A)
    deployment = apps_api.deployments[worker_id]
    assert deployment.metadata.annotations["mindroom.ai/worker-status"] == "failed"
    assert deployment.metadata.annotations["mindroom.ai/failure-reason"] == error_message
    assert deployment.metadata.annotations["mindroom.ai/startup-count"] == "1"
    assert deployment.metadata.annotations["mindroom.ai/last-started-at"] == "10.0"
    assert [event.phase for event in events] == ["failed"]


def test_kubernetes_backend_apply_deployment_failure_is_normalized(tmp_path: Path) -> None:
    """Deployment apply failures should surface as WorkerBackendError and emit failed progress."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=tmp_path / "mindroom-test-storage",
    )
    backend, _apps_api, core_api = _backend(runtime_paths=runtime_paths)

    def apply_deployment_with_failure(**_kwargs: object) -> object:
        msg = "deployment apply failed"
        raise RuntimeError(msg)

    backend._resources.apply_deployment = apply_deployment_with_failure

    events: list[WorkerReadyProgress] = []
    with pytest.raises(WorkerBackendError, match="deployment apply failed"):
        backend.ensure_worker(
            _spec(_TEST_SCOPED_WORKER_KEY_A),
            now=10.0,
            progress_sink=events.append,
        )

    assert [event.phase for event in events] == ["failed"]
    assert backend._worker_id(_TEST_SCOPED_WORKER_KEY_A) not in core_api.secrets


def test_kubernetes_backend_reports_failed_cold_start_progress() -> None:
    """Failed cold starts should surface a terminal failed progress event with the error."""
    backend, _apps_api, _core_api = _backend()
    events: list[WorkerReadyProgress] = []
    error_message = "worker never became ready"

    def _boom(
        _self: object,
        _deployment_name: str,
        *,
        timeout_seconds: float,
        deployment_ready_fn: object,
        on_poll_tick: Callable[[], None] | None = None,
    ) -> object:
        del deployment_ready_fn
        assert on_poll_tick is not None
        started_at = time.monotonic()
        deadline = started_at + timeout_seconds
        while True:
            elapsed_seconds = time.monotonic() - started_at
            if elapsed_seconds >= 2.0:
                raise WorkerBackendError(error_message)
            assert time.monotonic() < deadline
            on_poll_tick()
            time.sleep(0.01)

    backend._resources.wait_for_ready = MethodType(_boom, backend._resources)

    with pytest.raises(WorkerBackendError, match=error_message):
        backend.ensure_worker(
            _spec(_TEST_SCOPED_WORKER_KEY_A),
            now=10.0,
            progress_sink=events.append,
        )

    # Setup before the polling stub can already emit waiting.
    phases = [event.phase for event in events]
    assert phases[0] == "cold_start"
    assert phases[-1] == "failed"
    assert all(phase == "waiting" for phase in phases[1:-1])
    assert events[-1].error == error_message


def test_kubernetes_backend_ignores_progress_when_sink_is_absent() -> None:
    """Cold starts should still succeed when the first caller has no sink."""
    backend, _apps_api, _core_api = _backend()

    def _ready(
        self: object,
        deployment_name: str,
        *,
        timeout_seconds: float,
        deployment_ready_fn: object,
        on_poll_tick: object | None = None,
    ) -> object:
        del timeout_seconds, deployment_ready_fn
        assert on_poll_tick is not None
        return self.read_deployment(deployment_name)

    backend._resources.wait_for_ready = MethodType(_ready, backend._resources)

    backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0, progress_sink=None)


def test_kubernetes_backend_replays_progress_snapshot_to_late_joining_waiter() -> None:
    """A waiter that joins after cold_start should replay that state before terminal ready."""
    backend, _apps_api, _core_api = _backend()
    worker_key = _TEST_SCOPED_WORKER_KEY_A
    first_events: list[WorkerReadyProgress] = []
    second_events: list[WorkerReadyProgress] = []
    cold_start_seen = threading.Event()
    ready_gate = threading.Event()
    second_registered = threading.Event()
    errors: list[BaseException] = []
    handles: dict[str, object] = {}

    def first_sink(progress: WorkerReadyProgress) -> None:
        first_events.append(progress)
        if progress.phase == "cold_start":
            cold_start_seen.set()

    def second_sink(progress: WorkerReadyProgress) -> None:
        second_events.append(progress)
        if progress.phase == "cold_start":
            # Only the snapshot replayed when this late waiter subscribes can carry cold_start to it.
            second_registered.set()

    _install_real_elapsed_wait_for_ready(
        backend,
        ready_after_seconds=1.6,
        ready_gate=ready_gate,
    )

    def ensure_worker(name: str, *, progress_sink: Callable[[WorkerReadyProgress], None], now: float) -> None:
        try:
            handles[name] = backend.ensure_worker(
                _spec(worker_key),
                now=now,
                progress_sink=progress_sink,
            )
        except BaseException as exc:  # pragma: no cover - raised explicitly below
            errors.append(exc)

    first_thread = threading.Thread(
        target=ensure_worker,
        args=("first",),
        kwargs={"progress_sink": first_sink, "now": 10.0},
    )
    second_thread = threading.Thread(
        target=ensure_worker,
        args=("second",),
        kwargs={"progress_sink": second_sink, "now": 11.0},
    )

    first_thread.start()
    assert cold_start_seen.wait(timeout=3.0)
    second_thread.start()
    assert second_registered.wait(timeout=1.0)
    ready_gate.set()
    first_thread.join()
    second_thread.join()

    if errors:
        raise errors[0]

    assert [event.phase for event in first_events] == ["cold_start", "ready"]
    assert [event.phase for event in second_events] == ["cold_start", "ready"]
    assert handles["first"].worker_id == handles["second"].worker_id


def test_kubernetes_backend_keeps_digest_when_worker_name_prefix_is_long() -> None:
    """Long prefixes must still preserve the per-worker digest so names remain unique."""
    long_prefix = "mindroom-worker-prefix-that-is-intentionally-way-too-long-for-a-kubernetes-name"
    backend, _apps_api, _core_api = _backend(name_prefix=long_prefix)

    first = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_A), now=10.0)
    second = backend.ensure_worker(_spec(_TEST_SCOPED_WORKER_KEY_B), now=20.0)

    assert first.worker_id != second.worker_id
    assert len(first.worker_id) <= 63
    assert len(second.worker_id) <= 63


@pytest.mark.parametrize(
    ("prefix", "expected_prefix"),
    [("Agent_Worker.v2", "agent-worker-v2"), ("._-", "mindroom-worker")],
)
def test_worker_id_normalizes_the_name_prefix_to_a_dns_label(prefix: str, expected_prefix: str) -> None:
    """A configured prefix is lowercased with non-DNS characters replaced, and an empty result falls back."""
    worker_id = worker_id_for_key(_TEST_SCOPED_WORKER_KEY_A, prefix=prefix)

    assert re.fullmatch(rf"{expected_prefix}-[0-9a-f]{{24}}", worker_id)


def test_storage_preflight_reports_remaining_workers_in_paginated_inventory(monkeypatch: pytest.MonkeyPatch) -> None:
    """A partial page already containing a worker gives actionable removal guidance."""
    backend, apps_api, _core_api = _backend()
    response = _FakeRawResponse(b'{"items": [{}], "metadata": {"continue": "next"}}')
    monkeypatch.setattr(apps_api, "list_namespaced_deployment", lambda *_args, **_kwargs: response)
    with pytest.raises(WorkerBackendError, match=r"(?i)remove.*worker"):
        backend._resources.check_workers_absent_for_storage_upgrade(timeout_seconds=5.0)
    assert response.released
    assert apps_api.deleted_names == []


def _stamp_legacy_template(apps_api: _FakeAppsApi, worker_id: str, agent_name: str, *, keep_marker: bool) -> None:
    """Replace one Deployment with the one an older release wrote: a whole state root and that template's hash."""
    body = deepcopy(next(body for body in reversed(apps_api.created_bodies) if body["metadata"]["name"] == worker_id))
    for mount in body["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]:
        if mount.get("subPath") == f"agents/{agent_name}/workspace":
            mount.update(subPath=f"agents/{agent_name}", mountPath=f"/app/worker/agents/{agent_name}")
    annotations = body["metadata"]["annotations"]
    annotations["mindroom.ai/template-hash"] = kubernetes_resources_module._template_hash(body["spec"]["template"])
    if not keep_marker:
        del annotations["mindroom.ai/workspace-template-hash"]
    apps_api.deployments.pop(worker_id)
    apps_api.create_namespaced_deployment("chat", body)


@pytest.mark.parametrize(("phase", "gone"), [("Failed", True), ("Succeeded", True), ("Running", False)])
def test_kubernetes_pod_wait_ignores_finished_pods(
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    gone: bool,
) -> None:
    """An evicted or completed pod object left for garbage collection no longer runs, unlike a terminating one."""
    backend, _apps_api, core_api = _backend()
    pod = {"metadata": {"labels": {"mindroom.ai/worker-id": "old-worker"}}, "status": {"phase": phase}}
    monkeypatch.setattr(
        core_api,
        "list_namespaced_pod",
        lambda *_args, **_kwargs: _FakeRawResponse(json.dumps({"items": [pod]}).encode()),
    )
    monkeypatch.setattr(legacy_state_root_mounts, "_POD_EXIT_TIMEOUT_SECONDS", 0)

    if gone:
        legacy_state_root_mounts._wait_for_pods_to_exit(backend._resources, {"old-worker"})
    else:
        with pytest.raises(WorkerBackendError, match="did not stop"):
            legacy_state_root_mounts._wait_for_pods_to_exit(backend._resources, {"old-worker"})


def test_kubernetes_ensure_never_serves_a_live_old_template_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Until an old-template Deployment is gone, ensure fails; once it can be replaced, only the new template serves."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    handle = backend.ensure_worker(_spec("v1:tenant-123:shared:legacy"), now=10.0)
    _stamp_legacy_template(apps_api, handle.worker_id, "legacy", keep_marker=False)
    backend._invalidate_ready_worker(handle.worker_key)
    delete_deployment = apps_api.delete_namespaced_deployment

    def cluster_refuses_delete(*_args: object, **_kwargs: object) -> None:
        raise _FakeApiError(500)

    monkeypatch.setattr(apps_api, "delete_namespaced_deployment", cluster_refuses_delete)
    with pytest.raises(WorkerBackendError):
        backend.ensure_worker(_spec(handle.worker_key), now=20.0)

    monkeypatch.setattr(apps_api, "delete_namespaced_deployment", delete_deployment)
    backend.ensure_worker(_spec(handle.worker_key), now=30.0)

    assert handle.worker_id in apps_api.deleted_names
    served = apps_api.created_bodies[-1]
    assert "/app/worker/agents/legacy/workspace" in _storage_mounts(served)
    assert "/app/worker/agents/legacy" not in _storage_mounts(served)
    annotations = apps_api.deployments[handle.worker_id].metadata.annotations
    assert annotations["mindroom.ai/workspace-template-hash"] == annotations["mindroom.ai/template-hash"]


def _cut_over_to_scratch(
    backend: _KubernetesWorkerBackend,
    apps_api: _FakeAppsApi,
    ordinary_ids: set[str],
    base_labels: str,
) -> str:
    ordinary_config = backend.config
    scratch_config = replace(ordinary_config, scratch_url_template="https://workers.example.org/{worker}")
    backend.config = backend._resources.config = scratch_config
    user_agent_key = "v1:tenant-123:user_agent:@alice:example.org:code"
    scratch_id = backend.ensure_worker(
        WorkerSpec(
            named_worker_key(user_agent_key, "e" * 32),
            private_agent_names=frozenset(),
            state_scope_worker_key=user_agent_key,
            sandbox=WorkerSandboxConfig(),
            mirror_grantable_credentials=False,
        ),
        now=10.0,
    ).worker_id
    assert [worker.worker_id for worker in backend.list_workers(now=10.0)] == [scratch_id]
    assert apps_api.list_label_selectors[-1] == (
        f"{base_labels},mindroom.ai/off-cluster-scratch=true,mindroom.ai/tenant=test"
    )
    backend.config = backend._resources.config = ordinary_config
    assert {worker.worker_id for worker in backend.list_workers(now=10.0)} == ordinary_ids
    backend.config = backend._resources.config = scratch_config
    return scratch_id


@pytest.mark.parametrize("scratch_cutover", [False, True], ids=["ordinary", "scratch-cutover"])
def test_kubernetes_startup_stops_workers_whose_template_mounts_state_roots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    scratch_cutover: bool,
) -> None:
    """Old-template workers stop after a downgrade or mode change, and their pods exit first."""
    runtime_paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
    )
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths)
    handles = {
        name: backend.ensure_worker(_spec(f"v1:tenant-123:shared:{name}"), now=10.0)
        for name in ("current", "legacy", "downgraded", "idle", "broken")
    }
    for name in ("legacy", "downgraded", "idle", "broken"):
        # A downgrade rewrites the template and its hash but leaves this release's marker behind.
        _stamp_legacy_template(apps_api, handles[name].worker_id, name, keep_marker=name == "downgraded")
    apps_api.deployments[handles["idle"].worker_id].spec.replicas = 0
    base_labels = (
        "app.kubernetes.io/managed-by=mindroom,app.kubernetes.io/name=mindroom-worker,mindroom.ai/component=worker"
    )
    selector = f"{base_labels},mindroom.ai/tenant=test"
    scratch_id = (
        _cut_over_to_scratch(backend, apps_api, {handle.worker_id for handle in handles.values()}, base_labels)
        if scratch_cutover
        else None
    )

    pod_lists: list[object] = []

    def list_pods(namespace: str, **kwargs: object) -> _FakeRawResponse:
        assert namespace == "chat"
        pod_lists.append(kwargs["_request_timeout"])
        running = [handles["idle"].worker_id, "unrelated-worker"] if len(pod_lists) < 2 else ["unrelated-worker"]
        items = [{"metadata": {"labels": {"mindroom.ai/worker-id": worker_id}}} for worker_id in running]
        return _FakeRawResponse(json.dumps({"items": items}).encode())

    patch_deployment = apps_api.patch_namespaced_deployment
    patch_timeouts: list[object] = []

    def patch_unless_broken(name: str, namespace: str, body: dict[str, object], **kwargs: object) -> object:
        patch_timeouts.append(kwargs.get("_request_timeout"))
        if name == handles["broken"].worker_id:
            raise _FakeApiError(500)
        return patch_deployment(name, namespace, body)

    monkeypatch.setattr(core_api, "list_namespaced_pod", list_pods)
    monkeypatch.setattr(apps_api, "patch_namespaced_deployment", patch_unless_broken)
    monkeypatch.setattr(legacy_state_root_mounts, "_POD_POLL_INTERVAL_SECONDS", 0)

    # One Deployment that cannot be patched never leaves the others running, and fails startup.
    with (
        patch.object(apps_api, "list_namespaced_deployment", wraps=apps_api.list_namespaced_deployment) as inventory,
        capture_logs() as logs,
        pytest.raises(WorkerBackendError, match=handles["broken"].worker_id),
    ):
        legacy_state_root_mounts.retire_kubernetes_state_root_worker_mounts(backend._resources)
    inventory.assert_called_once_with(
        "chat",
        label_selector=selector,
        _preload_content=False,
        _request_timeout=legacy_state_root_mounts._REQUEST_TIMEOUT_SECONDS,
    )
    [warning] = [entry for entry in logs if entry["log_level"] == "warning"]
    assert warning["workers"] == [handles["legacy"].worker_id, handles["downgraded"].worker_id]
    assert patch_timeouts
    assert all(patch_timeouts)
    assert apps_api.deployments[handles["broken"].worker_id].spec.replicas == 1
    for name in ("legacy", "downgraded"):
        deployment = apps_api.deployments[handles[name].worker_id]
        assert deployment.spec.replicas == 0
        assert deployment.metadata.annotations["mindroom.ai/worker-status"] == "idle"
    assert apps_api.deployments[handles["current"].worker_id].spec.replicas == 1
    if scratch_id is not None:
        assert apps_api.deployments[scratch_id].spec.replicas == 1

    # The restarted primary stops what failed and waits for every old worker's pods, including scaled-down ones.
    handles["broken"] = handles["current"]
    legacy_state_root_mounts.retire_kubernetes_state_root_worker_mounts(backend._resources)
    assert len(pod_lists) == 2
    assert all(pod_lists)

    # Pods that never exit fail the bounded wait, and so startup.
    monkeypatch.setattr(legacy_state_root_mounts, "_POD_EXIT_TIMEOUT_SECONDS", 0)
    pod_lists.clear()
    with pytest.raises(WorkerBackendError, match="did not stop"):
        legacy_state_root_mounts.retire_kubernetes_state_root_worker_mounts(backend._resources)


def _shared_directory_backend(tmp_path: Path) -> tuple[_KubernetesWorkerBackend, _FakeAppsApi, RuntimePaths]:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
agents:
  alpha:
    display_name: Alpha
    worker_scope: shared
  beta:
    display_name: Beta
    worker_scope: shared
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip(),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=tmp_path / "storage")
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    create_shared_directory(runtime_paths, owner="alpha", name="report")
    return backend, apps_api, runtime_paths


def _share_mounts(body: dict[str, object]) -> list[dict[str, object]]:
    volume_mounts = body["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]  # type: ignore[index]
    return [mount for mount in volume_mounts if "shared_directories" in str(mount["mountPath"])]


def test_kubernetes_workers_mount_shared_directories_for_owner_and_members(tmp_path: Path) -> None:
    """The owner's pod mounts its shared directory writable and an invited agent's pod read-only."""
    backend, apps_api, runtime_paths = _shared_directory_backend(tmp_path)
    add_shared_directory_member(runtime_paths, owner="alpha", name="report", member="beta")

    backend.ensure_worker(_spec("v1:tenant-123:shared:alpha"), now=10.0)
    backend.ensure_worker(_spec("v1:tenant-123:shared:beta"), now=10.0)

    alpha_body, beta_body = apps_api.created_bodies
    share_mount = {
        "name": "worker-storage",
        "mountPath": "/app/worker/shared_directories/alpha/report",
        "subPath": "shared_directories/alpha/report",
    }
    assert _share_mounts(alpha_body) == [share_mount]
    assert _share_mounts(beta_body) == [{**share_mount, "readOnly": True}]


def test_kubernetes_ready_cache_rechecks_shared_directories(tmp_path: Path) -> None:
    """A cached ready worker is not reused after an invitation or access change, so its Deployment gets the mount."""
    backend, apps_api, runtime_paths = _shared_directory_backend(tmp_path)
    first = backend.ensure_worker(_spec("v1:tenant-123:shared:beta"), now=10.0)
    backend.ensure_worker(_spec("v1:tenant-123:shared:beta"), now=15.0)
    assert len(apps_api.created_bodies) == 1
    assert _share_mounts(apps_api.created_bodies[0]) == []

    add_shared_directory_member(runtime_paths, owner="alpha", name="report", member="beta")
    backend.ensure_worker(_spec("v1:tenant-123:shared:beta"), now=20.0)

    assert apps_api.deleted_names == [first.worker_id]
    assert _share_mounts(apps_api.created_bodies[-1]) == [
        {
            "name": "worker-storage",
            "mountPath": "/app/worker/shared_directories/alpha/report",
            "subPath": "shared_directories/alpha/report",
            "readOnly": True,
        },
    ]

    add_shared_directory_member(runtime_paths, owner="alpha", name="report", member="beta", access="write")
    backend.ensure_worker(_spec("v1:tenant-123:shared:beta"), now=25.0)

    assert apps_api.deleted_names == [first.worker_id, first.worker_id]
    assert _share_mounts(apps_api.created_bodies[-1]) == [
        {
            "name": "worker-storage",
            "mountPath": "/app/worker/shared_directories/alpha/report",
            "subPath": "shared_directories/alpha/report",
        },
    ]


# `mine` is the one agent a tailnet SSH launch may mark: per person and agent, and admitting that person alone.
_SSH_AGENT = """
    display_name: Mine
    worker_scope: user_agent
    tailnet_ssh: true
    access:
      users: ["@alice:example.org"]
      members_of_rooms: []
""".strip("\n")
_SSH_WORKER_KEY = "v1:tenant-123:user_agent:~@alice:example.org:mine"
_SSH_LABEL = "mindroom.ai/tailnet-ssh"
_API_PORT = {"name": "api", "port": 8766, "targetPort": 8766}
_SSH_PORT = {"name": "ssh", "port": 2222, "targetPort": 2222}


def _ssh_backend(
    tmp_path: Path,
    *,
    include_alias: bool = False,
    tailnet_ssh_release_id: str | None = None,
) -> tuple[_KubernetesWorkerBackend, _FakeAppsApi, _FakeCoreApi, RuntimePaths]:
    alias = _SSH_AGENT.replace("tailnet_ssh: true", "tailnet_ssh: false")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        f"agents:\n  mine:\n{_SSH_AGENT}\n"
        + (f"  mine_:\n{alias}\n" if include_alias else "")
        + """
  helper:
    display_name: Helper
    worker_scope: user
  code:
    display_name: Code
    worker_scope: shared
  solo:
    display_name: Solo
models:
  default:
    provider: openai
    id: gpt-6-astra
router:
  model: default
""".lstrip("\n"),
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=tmp_path / "storage")
    backend, apps_api, core_api = _backend(runtime_paths=runtime_paths, tailnet_ssh_release_id=tailnet_ssh_release_id)
    return backend, apps_api, core_api, runtime_paths


def _container_ports(body: dict[str, object]) -> list[dict[str, object]]:
    return body["spec"]["template"]["spec"]["containers"][0]["ports"]  # type: ignore[index]


def test_marked_pod_has_label_port_and_service_port(tmp_path: Path) -> None:
    """An eligible launch labels the Deployment and its pods and opens 2222 on the pod and its Service."""
    backend, apps_api, core_api, _runtime_paths = _ssh_backend(tmp_path)

    backend.ensure_worker(_spec(_SSH_WORKER_KEY, private_agent_names=frozenset()), now=10.0)

    [body] = apps_api.created_bodies
    assert body["metadata"]["labels"][_SSH_LABEL] == "true"
    assert body["spec"]["template"]["metadata"]["labels"][_SSH_LABEL] == "true"
    # A selector is immutable and names the worker, so the mark never enters it.
    assert _SSH_LABEL not in body["spec"]["selector"]["matchLabels"]
    assert _container_ports(body) == [{"containerPort": 8766, "name": "api"}, {"containerPort": 2222, "name": "ssh"}]
    [service] = core_api.created_bodies
    assert service["spec"]["ports"] == [_API_PORT, _SSH_PORT]
    assert _SSH_LABEL not in service["spec"]["selector"]


@pytest.mark.parametrize(
    ("worker_key", "state_scope_worker_key"),
    [
        ("v1:tenant-123:user:~@alice:example.org", None),
        ("v1:tenant-123:shared:code", None),
        ("v1:tenant-123:unscoped:solo", None),
        (script_worker_key_for_run(_SSH_WORKER_KEY, f"script-{'a' * 32}"), _SSH_WORKER_KEY),
    ],
    ids=["user", "shared", "unscoped", "script"],
)
def test_unmarked_scopes_have_no_ssh_port_or_label(
    tmp_path: Path,
    worker_key: str,
    state_scope_worker_key: str | None,
) -> None:
    """Without an opted-in route, the worker and Service have only the runner port."""
    backend, apps_api, core_api, _runtime_paths = _ssh_backend(tmp_path)

    spec = _spec(worker_key, private_agent_names=frozenset(), state_scope_worker_key=state_scope_worker_key)

    handle = backend.ensure_worker(spec, now=10.0)

    [body] = apps_api.created_bodies
    assert _SSH_LABEL not in body["metadata"]["labels"]
    assert _SSH_LABEL not in body["spec"]["template"]["metadata"]["labels"]
    assert _container_ports(body) == [{"containerPort": 8766, "name": "api"}]
    assert core_api.created_bodies[0]["spec"]["ports"] == [_API_PORT]
    assert handle.ssh_endpoint is None


def test_kubernetes_stamps_the_release_identity_only_on_marked_pods(tmp_path: Path) -> None:
    """The release identity does not affect unmarked pods or immutable selectors."""
    release_id = "a" * 32
    release_label = "mindroom.ai/tailnet-ssh-release"
    backend, apps_api, _core_api, _runtime_paths = _ssh_backend(tmp_path, tailnet_ssh_release_id=release_id)
    backend.ensure_worker(_spec(_SSH_WORKER_KEY, private_agent_names=frozenset()), now=10.0)
    backend.ensure_worker(_spec("v1:tenant-123:shared:code", private_agent_names=frozenset()), now=10.0)

    marked, plain = apps_api.created_bodies
    assert marked["spec"]["template"]["metadata"]["labels"][release_label] == release_id
    assert release_label not in marked["spec"]["selector"]["matchLabels"]
    assert release_label not in plain["spec"]["template"]["metadata"]["labels"]


def test_kubernetes_handle_endpoint_follows_the_deployment_label(tmp_path: Path) -> None:
    """A handle has an SSH endpoint exactly when its Deployment carries the mark, from the ready cache too."""
    backend, apps_api, _core_api, _runtime_paths = _ssh_backend(tmp_path)

    first = backend.ensure_worker(_spec(_SSH_WORKER_KEY, private_agent_names=frozenset()), now=10.0)

    endpoint = WorkerSshEndpoint(
        host=f"{first.worker_id}.chat.svc.cluster.local",
        port=2222,
        projection_dir=backend.storage_root / "workers" / worker_dir_name(_SSH_WORKER_KEY) / ".runtime" / "ssh",
    )
    assert first.ssh_endpoint == endpoint
    reads = len(apps_api.read_names)
    cached = backend.ensure_worker(_spec(_SSH_WORKER_KEY, private_agent_names=frozenset()), now=11.0)
    touched = backend.touch_worker(_SSH_WORKER_KEY, now=12.0)
    assert len(apps_api.read_names) == reads
    assert cached.ssh_endpoint == endpoint
    assert touched is not None
    assert touched.ssh_endpoint == endpoint
    assert [handle.ssh_endpoint for handle in backend.list_workers(now=13.0)] == [endpoint]

    # The label is the mark: a Deployment of the same worker without it has no endpoint.
    del apps_api.deployments[first.worker_id].metadata.labels[_SSH_LABEL]
    assert [handle.ssh_endpoint for handle in backend.list_workers(now=13.0)] == [None]


def test_kubernetes_service_ports_follow_the_mark_in_both_directions(tmp_path: Path) -> None:
    """Re-applying a Service replaces its ports, so one that loses the mark no longer exposes 2222."""
    backend, _apps_api, core_api, _runtime_paths = _ssh_backend(tmp_path)

    def applied_ports() -> list[str]:
        return [port.name for port in core_api.services["worker"].spec.ports]

    backend._resources.apply_service("worker", ssh=True)
    assert applied_ports() == ["api", "ssh"]
    backend._resources.apply_service("worker", ssh=False)
    assert applied_ports() == ["api"]
    backend._resources.apply_service("worker", ssh=True)
    assert applied_ports() == ["api", "ssh"]


def test_installed_client_sends_secret_and_service_patches_as_merge_patches(tmp_path: Path) -> None:
    """The installed Kubernetes client sends both patches as JSON merge patches, with a Secret's null entry kept.

    The fakes stand in for the client everywhere else. A release of the client can change how a patch is sent, as 36
    and 37 did, so here the client itself talks to a local HTTP server that records what arrives.
    """
    kubernetes_client = pytest.importorskip("kubernetes.client")
    patches: list[tuple[str, str | None, dict[str, Any]]] = []

    class ApiServer(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def do_GET(self) -> None:
            self._answer()

        def do_PATCH(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            patches.append((self.path, self.headers["Content-Type"], body))
            self._answer()

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

    backend, _apps_api, _core_api, _runtime_paths = _ssh_backend(tmp_path)
    with ThreadingHTTPServer(("127.0.0.1", 0), ApiServer) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        configuration = kubernetes_client.Configuration(host=f"http://127.0.0.1:{server.server_port}")
        backend._resources.core_api = kubernetes_client.CoreV1Api(kubernetes_client.ApiClient(configuration))
        try:
            backend._resources.apply_auth_secret(worker_key=_SSH_WORKER_KEY, worker_id="worker")
            backend._resources.apply_service("worker", ssh=True)
        finally:
            server.shutdown()

    (secret_path, secret_type, secret), (service_path, service_type, service) = patches
    assert (secret_path, secret_type) == ("/api/v1/namespaces/chat/secrets/worker", _MERGE_PATCH)
    assert secret["data"][CREDENTIALS_ENCRYPTION_KEY_ENV] is None
    assert (service_path, service_type) == ("/api/v1/namespaces/chat/services/worker", _MERGE_PATCH)
    assert service["spec"]["ports"] == [_API_PORT, _SSH_PORT]


@pytest.mark.parametrize("value", ["true", "false"])
def test_kubernetes_config_reserves_the_tailnet_ssh_label(tmp_path: Path, value: str) -> None:
    """An operator label cannot mark a worker, because only an eligible launch sets the tailnet SSH label."""
    backend, _apps_api, _core_api, _runtime_paths = _ssh_backend(tmp_path)
    with pytest.raises(WorkerBackendError, match=r"must not set mindroom\.ai/tailnet-ssh"):
        replace(backend.config, extra_labels={"mindroom.ai/tenant": "test", _SSH_LABEL: value})

    config_dir = tmp_path / "cfg"
    config_dir.mkdir()
    config_path = config_dir / "config.yaml"
    config_path.write_text("agents: {}\n", encoding="utf-8")
    (config_dir / ".env").write_text(
        "MINDROOM_WORKER_BACKEND=kubernetes\n"
        "MINDROOM_KUBERNETES_WORKER_IMAGE=test-image\n"
        "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME=test-pvc\n"
        f"MINDROOM_KUBERNETES_WORKER_LABELS_JSON={json.dumps({_SSH_LABEL: value})}",
        encoding="utf-8",
    )
    with pytest.raises(WorkerBackendError, match=r"must not set mindroom\.ai/tailnet-ssh"):
        KubernetesWorkerBackendConfig.from_runtime(resolve_primary_runtime_paths(config_path=config_path))


def test_kubernetes_ready_cache_rechecks_the_ssh_mark(tmp_path: Path) -> None:
    """Opting an agent in or out leaves the launch digest alone, so the ready cache compares the mark itself."""
    backend, apps_api, _core_api, _runtime_paths = _ssh_backend(tmp_path)
    marked_launch = _launch_of(backend)
    opted_out = marked_launch.config.model_copy(deep=True)
    opted_out.agents["mine"].tailnet_ssh = False
    plain_launch = _build_worker_launch_config(
        opted_out,
        tool_validation_snapshot=deepcopy(_TEST_TOOL_VALIDATION_SNAPSHOT),
    )
    assert plain_launch.digest == marked_launch.digest
    spec = _spec(_SSH_WORKER_KEY, private_agent_names=frozenset())

    _BACKEND_LAUNCHES[backend] = plain_launch
    plain = backend.ensure_worker(spec, now=10.0)
    _BACKEND_LAUNCHES[backend] = marked_launch
    marked = backend.ensure_worker(spec, now=11.0)
    _BACKEND_LAUNCHES[backend] = plain_launch
    plain_again = backend.ensure_worker(spec, now=12.0)

    assert [_SSH_LABEL in body["metadata"]["labels"] for body in apps_api.created_bodies] == [False, True, False]
    assert apps_api.deleted_names == [plain.worker_id, plain.worker_id]
    assert plain.ssh_endpoint is None
    assert marked.ssh_endpoint is not None
    assert plain_again.ssh_endpoint is None


def test_joining_a_directory_keeps_the_kubernetes_mark(tmp_path: Path) -> None:
    """A new read-only mount replaces the cached worker without changing its SSH mark."""
    backend, apps_api, core_api, runtime_paths = _ssh_backend(tmp_path)
    create_shared_directory(runtime_paths, owner="code", name="report")
    first = backend.ensure_worker(_spec(_SSH_WORKER_KEY, private_agent_names=frozenset()), now=10.0)
    assert first.ssh_endpoint is not None

    add_shared_directory_member(runtime_paths, owner="code", name="report", member="mine")
    second = backend.ensure_worker(_spec(_SSH_WORKER_KEY, private_agent_names=frozenset()), now=15.0)
    cached = backend.ensure_worker(_spec(_SSH_WORKER_KEY, private_agent_names=frozenset()), now=16.0)

    assert apps_api.deleted_names == [first.worker_id]
    marked, joined = apps_api.created_bodies
    assert (
        marked["metadata"]["annotations"][ANNOTATION_TEMPLATE_HASH]
        != (joined["metadata"]["annotations"][ANNOTATION_TEMPLATE_HASH])
    )
    assert _share_mounts(joined)[0]["readOnly"] is True
    assert joined["metadata"]["labels"][_SSH_LABEL] == "true"
    assert joined["spec"]["template"]["metadata"]["labels"][_SSH_LABEL] == "true"
    assert _container_ports(joined) == [{"containerPort": 8766, "name": "api"}, {"containerPort": 2222, "name": "ssh"}]
    assert [port.name for port in core_api.services[first.worker_id].spec.ports] == ["api", "ssh"]
    assert second.ssh_endpoint is not None
    assert cached.ssh_endpoint == second.ssh_endpoint


def test_ambiguous_agent_name_is_never_marked(tmp_path: Path) -> None:
    """`mine` and `mine_` share one worker key, so its worker is no one agent's and is never launched with the mark."""
    backend, apps_api, core_api, _runtime_paths = _ssh_backend(tmp_path, include_alias=True)
    launch = _launch_of(backend)
    assert launch.config.agents["mine"].tailnet_ssh
    assert not launch.config.agents["mine_"].tailnet_ssh

    # The mount planner refuses the key before any template is rendered, so no container exists to carry a mark.
    with pytest.raises(WorkerBackendError, match="ambiguous normalized agent name"):
        backend.ensure_worker(_spec(_SSH_WORKER_KEY, private_agent_names=frozenset()), now=10.0)
    assert apps_api.created_bodies == []
    assert core_api.created_bodies == []


def test_kubernetes_pinned_worker_has_no_mark(tmp_path: Path) -> None:
    """Pinning a run to a worker does not make the run an SSH target."""
    backend, apps_api, core_api, _runtime_paths = _ssh_backend(tmp_path)
    script_key = script_worker_key_for_run(_SSH_WORKER_KEY, f"script-{'a' * 32}")

    spec = _spec(script_key, private_agent_names=frozenset(), state_scope_worker_key=_SSH_WORKER_KEY)

    handle = backend.ensure_worker(spec, now=10.0)

    assert _SSH_LABEL not in apps_api.created_bodies[0]["metadata"]["labels"]
    assert _container_ports(apps_api.created_bodies[0]) == [{"containerPort": 8766, "name": "api"}]
    assert core_api.created_bodies[0]["spec"]["ports"] == [_API_PORT]
    assert handle.ssh_endpoint is None


def test_kubernetes_sandbox_empty_scratch_strips_mounts_credentials_and_stamps_label(tmp_path: Path) -> None:
    """Empty-scratch sandbox omits workspace, shared, knowledge, and mirrored credentials, and stamps its label."""
    storage_root = tmp_path / "storage"
    kb_dir = storage_root / "kb" / "docs"
    kb_dir.mkdir(parents=True)
    workspace = storage_root / "agents" / "general" / "workspace"
    workspace.mkdir(parents=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n"
        "  default:\n"
        "    provider: openai\n"
        "    id: gpt-4o\n"
        "agents:\n"
        "  general:\n"
        "    display_name: General\n"
        "    worker_scope: user_agent\n"
        "    knowledge_bases: [docs]\n"
        "knowledge_bases:\n"
        "  docs:\n"
        f"    path: {kb_dir}\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    create_shared_directory(runtime_paths, owner="general", name="shared_out")
    creds_manager = get_runtime_credentials_manager(runtime_paths)
    creds_manager.save_credentials("openai", {"api_key": "sk-secret"})

    backend, apps_api, _core_api = _backend(
        runtime_paths=runtime_paths,
        applied_config=load_config(runtime_paths),
        worker_grantable_credentials=frozenset({"openai"}),
    )
    user_agent_key = "v1:tenant-123:user_agent:@alice:example.org:general"
    normal_key = named_worker_key(user_agent_key, "a" * 32)
    sandbox_key = named_worker_key(user_agent_key, "b" * 32)
    normal_spec = WorkerSpec(
        normal_key,
        private_agent_names=frozenset(),
        state_scope_worker_key=user_agent_key,
    )
    sandbox_spec = WorkerSpec(
        sandbox_key,
        private_agent_names=frozenset(),
        state_scope_worker_key=user_agent_key,
        sandbox=WorkerSandboxConfig(),
        mirror_grantable_credentials=False,
    )

    normal_handle = backend.ensure_worker(normal_spec, now=10.0)
    sandbox_handle = backend.ensure_worker(sandbox_spec, now=11.0)
    cached_handle = backend.ensure_worker(sandbox_spec, now=12.0)
    assert cached_handle.worker_key == sandbox_handle.worker_key
    assert len(apps_api.created_bodies) == 2

    normal_body, sandbox_body = apps_api.created_bodies
    normal_mount_paths = [
        m["mountPath"] for m in normal_body["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    ]
    assert any("agents/general/workspace" in path for path in normal_mount_paths)
    assert any("shared_out" in path for path in normal_mount_paths)
    assert any("kb/docs" in path for path in normal_mount_paths)
    assert LABEL_WORKER_SANDBOX not in normal_body["metadata"]["labels"]
    assert _ANNOTATION_SANDBOX not in normal_body["metadata"]["annotations"]
    assert sandbox_body["metadata"]["labels"][LABEL_WORKER_SANDBOX] == "true"
    assert sandbox_body["spec"]["template"]["metadata"]["labels"][LABEL_WORKER_SANDBOX] == "true"
    assert LABEL_WORKER_SANDBOX not in sandbox_body["spec"]["selector"]["matchLabels"]
    assert parse_sandbox_annotation(sandbox_body["metadata"]["annotations"]) == WorkerSandboxConfig()

    sandbox_mounts = sandbox_body["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    mount_paths = [mount["mountPath"] for mount in sandbox_mounts]
    assert not any("agents/general/workspace" in path for path in mount_paths)
    assert not any("shared_out" in path for path in mount_paths)
    assert not any("kb/docs" in path for path in mount_paths)
    assert "/tmp" in mount_paths  # noqa: S108
    assert len(sandbox_mounts) == 4

    normal_shared = worker_root_path(storage_root, normal_handle.worker_key) / ".shared_credentials"
    sandbox_shared = worker_root_path(storage_root, sandbox_handle.worker_key) / ".shared_credentials"
    assert any(path.name.startswith("openai") for path in normal_shared.iterdir())
    assert list(sandbox_shared.iterdir()) == []


@pytest.mark.parametrize(
    ("mount_dir", "read_only", "expected_subpath"),
    [
        ("scratch/job1", False, "agents/general/workspace/scratch/job1"),
        ("scratch/job1", True, "agents/general/workspace/scratch/job1"),
    ],
)
def test_kubernetes_sandbox_mount_dir_mounts_only_requested_subpath(
    tmp_path: Path,
    mount_dir: str,
    read_only: bool,
    expected_subpath: str,
) -> None:
    """mount_dir mounts only that validated workspace subpath (RW or RO) and strips shared/knowledge mounts."""
    storage_root = tmp_path / "storage"
    (storage_root / "agents" / "general" / "workspace" / "scratch" / "job1").mkdir(parents=True)
    kb_dir = storage_root / "kb" / "docs"
    kb_dir.mkdir(parents=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n"
        "  default:\n"
        "    provider: openai\n"
        "    id: gpt-4o\n"
        "agents:\n"
        "  general:\n"
        "    display_name: General\n"
        "    worker_scope: user_agent\n"
        "    knowledge_bases: [docs]\n"
        "knowledge_bases:\n"
        "  docs:\n"
        f"    path: {kb_dir}\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=storage_root)
    create_shared_directory(runtime_paths, owner="general", name="shared_out")
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths, applied_config=load_config(runtime_paths))
    user_agent_key = "v1:tenant-123:user_agent:@alice:example.org:general"
    sandbox_key = named_worker_key(user_agent_key, "c" * 32)
    sandbox = WorkerSandboxConfig(mount_dir=mount_dir, mount_read_only=read_only)
    spec = WorkerSpec(
        sandbox_key,
        private_agent_names=frozenset(),
        state_scope_worker_key=user_agent_key,
        sandbox=sandbox,
        mirror_grantable_credentials=False,
    )

    backend.ensure_worker(spec, now=10.0)
    body = apps_api.created_bodies[0]
    mounts = body["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
    workspace_mounts = [m for m in mounts if m.get("subPath", "").startswith("agents/")]
    assert len(workspace_mounts) == 1
    assert workspace_mounts[0]["subPath"] == expected_subpath
    assert workspace_mounts[0]["mountPath"] == f"/app/worker/{expected_subpath}"
    assert workspace_mounts[0].get("readOnly") is (True if read_only else None)
    assert not any("shared_out" in m["mountPath"] or "kb/docs" in m["mountPath"] for m in mounts)
    assert body["spec"]["template"]["metadata"]["labels"][LABEL_WORKER_SANDBOX] == "true"
    assert parse_sandbox_annotation(body["metadata"]["annotations"]) == sandbox


def test_kubernetes_sandbox_mount_dir_refuses_missing_file_and_symlink(tmp_path: Path) -> None:
    """Root, hidden/dot-prefixed, missing, file, or symlinked mount_dir raises WorkerBackendError without creating dirs."""
    storage_root = tmp_path / "storage"
    workspace = storage_root / "agents" / "general" / "workspace"
    workspace.mkdir(parents=True)
    (workspace / ".mindroom").mkdir()
    (workspace / ".config").mkdir()
    (workspace / "a" / ".git").mkdir(parents=True)
    (workspace / "not_a_dir.txt").write_text("x", encoding="utf-8")
    outside = tmp_path / "outside"
    outside.mkdir()
    (workspace / "escape_link").symlink_to(outside)
    user_agent_key = "v1:tenant-123:user_agent:@alice:example.org:general"
    runtime_paths = resolve_primary_runtime_paths(config_path=Path("config.yaml"), storage_path=storage_root)
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)

    for bad_dir, expected_pattern in (
        (".", "not the workspace root"),
        (".mindroom", "hidden or dot-prefixed"),
        (".config", "hidden or dot-prefixed"),
        ("a/.git", "hidden or dot-prefixed"),
        ("missing/sub", "real directory without symlinks"),
        ("not_a_dir.txt", "real directory without symlinks"),
        ("escape_link", "real directory without symlinks"),
    ):
        spec = WorkerSpec(
            named_worker_key(user_agent_key, "d" * 32),
            private_agent_names=frozenset(),
            state_scope_worker_key=user_agent_key,
            sandbox=WorkerSandboxConfig(mount_dir=bad_dir),
            mirror_grantable_credentials=False,
        )
        with pytest.raises(WorkerBackendError, match=expected_pattern):
            backend.ensure_worker(spec, now=10.0)
    assert not (workspace / "missing").exists()
    assert apps_api.created_bodies == []


@pytest.mark.parametrize("scope", ["user_agent", "user"])
def test_kubernetes_sandbox_reconcile_preserves_sandbox_and_blocks_extra_label(
    tmp_path: Path,
    scope: Literal["user_agent", "user"],
) -> None:
    """Reconciliation preserves sandbox mounts/labels via annotation, and extra_labels cannot forge the label."""
    storage_root = tmp_path / "storage"
    (storage_root / "agents" / "general" / "workspace" / "sub").mkdir(parents=True)
    (storage_root / "agents" / "other" / "workspace" / "sub").mkdir(parents=True)
    config = Config(agents={name: AgentConfig(display_name=name, worker_scope=scope) for name in ("general", "other")})
    runtime_paths = resolve_primary_runtime_paths(config_path=Path("config.yaml"), storage_path=storage_root)
    backend, apps_api, _core_api = _backend(
        runtime_paths=runtime_paths,
        reconcile_pod_templates=True,
        applied_config=config,
    )
    with pytest.raises(WorkerBackendError, match=r"must not set mindroom\.ai/worker-sandbox"):
        replace(backend.config, extra_labels={"mindroom.ai/tenant": "test", LABEL_WORKER_SANDBOX: "true"})

    state_key = f"v1:tenant-123:{scope}:@alice:example.org"
    if scope == "user_agent":
        state_key += ":general"
    sandbox = WorkerSandboxConfig(mount_dir="sub", mount_read_only=True)
    make_worker_key = subagent_worker_key if scope == "user" else named_worker_key
    sandbox_key = make_worker_key(state_key, "f" * 32)
    spec = WorkerSpec(
        sandbox_key,
        private_agent_names=frozenset(),
        state_scope_worker_key=state_key,
        sandbox=sandbox,
        sandbox_agent_name="general" if scope == "user" else None,
        mirror_grantable_credentials=False,
    )
    if scope == "user":
        with pytest.raises(WorkerBackendError, match="single agent workspace"):
            backend._plan_workspace_mounts(
                replace(spec, sandbox_agent_name=None),
                _launch_of(backend),
                create_shared=False,
            )
    handle = backend.ensure_worker(spec, now=10.0)
    deployment = apps_api.deployments[handle.worker_id]
    deployment.spec.replicas = 0
    deployment.metadata.annotations["mindroom.ai/worker-status"] = "idle"
    deployment.metadata.annotations[ANNOTATION_WORKER_IMAGE] = "runner/tools@sha256:" + "a" * 64
    idle = backend._handle_from_deployment(deployment, now=20.0)
    assert backend._reconcile_worker_deployment(idle, now=20.0) is None

    deployment.metadata.annotations[ANNOTATION_TEMPLATE_HASH] = "stale-hash"

    assert (
        backend._is_reconcile_candidate(
            deployment,
            handle=backend._handle_from_deployment(deployment, now=20.0),
            launch=_launch_of(backend),
            scaled_down=False,
        )
        is True
    )
    reconciled = backend._reconcile_worker_deployment(backend._handle_from_deployment(deployment, now=20.0), now=20.0)
    assert reconciled is not None
    reconciled_body = apps_api.created_bodies[-1]
    assert reconciled_body["spec"]["template"]["spec"]["containers"][0]["image"] == backend.config.image
    assert reconciled_body["metadata"]["labels"][LABEL_WORKER_SANDBOX] == "true"
    assert parse_sandbox_annotation(reconciled_body["metadata"]["annotations"]) == sandbox
    workspace_mounts = [
        m
        for m in reconciled_body["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
        if m.get("subPath", "").startswith("agents/")
    ]
    assert workspace_mounts == [
        {
            "name": "worker-storage",
            "mountPath": "/app/worker/agents/general/workspace/sub",
            "subPath": "agents/general/workspace/sub",
            "readOnly": True,
        },
    ]


def test_kubernetes_sandbox_startup_manifest_pins_mount_inode(tmp_path: Path) -> None:
    """Startup manifest pins sandbox_mount path + inode for mount_dir and omits it otherwise."""
    storage_root = tmp_path / "storage"
    mounted_dir = storage_root / "agents" / "general" / "workspace" / "scratch" / "job1"
    mounted_dir.mkdir(parents=True)
    expected_ino = os.lstat(mounted_dir).st_ino
    user_agent_key = "v1:tenant-123:user_agent:@alice:example.org:general"
    runtime_paths = resolve_primary_runtime_paths(config_path=Path("config.yaml"), storage_path=storage_root)
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)

    mounted_key = named_worker_key(user_agent_key, "a" * 32)
    mounted_sandbox = WorkerSandboxConfig(mount_dir="scratch/job1", mount_read_only=True)
    mounted_handle = backend.ensure_worker(
        WorkerSpec(
            mounted_key,
            private_agent_names=frozenset(),
            state_scope_worker_key=user_agent_key,
            sandbox=mounted_sandbox,
            mirror_grantable_credentials=False,
        ),
        now=10.0,
    )
    mounted_manifest = _load_startup_manifest(backend, worker_key=mounted_key)
    assert mounted_manifest[STARTUP_MANIFEST_SANDBOX_MOUNT] == {
        "path": "/app/worker/agents/general/workspace/scratch/job1",
        "ino": expected_ino,
    }

    deployment = apps_api.deployments[mounted_handle.worker_id]
    assert (
        backend._resources.deployment_template_drifted(
            deployment,
            worker_key=mounted_key,
            worker_id=mounted_handle.worker_id,
            state_subpath=backend._state_subpath(mounted_key),
            launch=_launch_of(backend),
            private_agent_names=frozenset(),
            state_scope_worker_key=user_agent_key,
            sandbox=mounted_sandbox,
        )
        is False
    )
    # Swapping the directory changes its inode and is detected as template drift.
    mounted_dir.rename(mounted_dir.with_name("job1-old"))
    mounted_dir.mkdir()
    assert os.lstat(mounted_dir).st_ino != expected_ino
    assert (
        backend._resources.deployment_template_drifted(
            deployment,
            worker_key=mounted_key,
            worker_id=mounted_handle.worker_id,
            state_subpath=backend._state_subpath(mounted_key),
            launch=_launch_of(backend),
            private_agent_names=frozenset(),
            state_scope_worker_key=user_agent_key,
            sandbox=mounted_sandbox,
        )
        is True
    )

    # Empty-scratch sandbox and ordinary non-sandboxed worker omit sandbox_mount.
    scratch_key = named_worker_key(user_agent_key, "b" * 32)
    backend.ensure_worker(
        WorkerSpec(
            scratch_key,
            private_agent_names=frozenset(),
            state_scope_worker_key=user_agent_key,
            sandbox=WorkerSandboxConfig(),
            mirror_grantable_credentials=False,
        ),
        now=10.0,
    )
    assert STARTUP_MANIFEST_SANDBOX_MOUNT not in _load_startup_manifest(backend, worker_key=scratch_key)

    backend.ensure_worker(WorkerSpec(user_agent_key, private_agent_names=frozenset()), now=10.0)
    assert STARTUP_MANIFEST_SANDBOX_MOUNT not in _load_startup_manifest(backend, worker_key=user_agent_key)


def test_kubernetes_sandbox_pod_filters_extra_env_and_authenticated_proxy_urls(tmp_path: Path) -> None:
    """Sandbox pods keep only safe infra vars and credential-free proxies; ordinary workers stay unchanged."""
    storage_root = tmp_path / "storage"
    (storage_root / "agents" / "general" / "workspace").mkdir(parents=True)
    user_agent_key = "v1:tenant-123:user_agent:@alice:example.org:general"
    runtime_paths = resolve_primary_runtime_paths(config_path=Path("config.yaml"), storage_path=storage_root)
    extra_env = {
        "HTTP_PROXY": "http://egress.cluster.local:3128",
        "https_proxy": "https://egress.cluster.local:8443",
        "ALL_PROXY": "socks5://egress.cluster.local:1080",
        "NO_PROXY": "localhost,127.0.0.1,.svc",
        "no_proxy": "localhost",
        "SSL_CERT_FILE": "/etc/ssl/certs/ca-certificates.crt",
        "TZ": "UTC",
        "MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS": "240",
        "HTTPS_PROXY": "http://user:secret@proxy.internal:3128",
        "http_proxy": "token@proxy.internal:3128",
        "all_proxy": "http://[::1",
        "CUSTOM_API_SECRET": "top-secret-value",
        "MINDROOM_CUSTOM_EXTRA": "should-be-dropped-on-sandbox",
    }
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths, extra_env=extra_env)

    sandbox_key = named_worker_key(user_agent_key, "e" * 32)
    backend.ensure_worker(
        WorkerSpec(
            sandbox_key,
            private_agent_names=frozenset(),
            state_scope_worker_key=user_agent_key,
            sandbox=WorkerSandboxConfig(),
            mirror_grantable_credentials=False,
        ),
        now=10.0,
    )
    sandbox_body = apps_api.created_bodies[-1]
    sandbox_env = {
        entry["name"]: entry.get("value") for entry in sandbox_body["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    assert sandbox_env["HTTP_PROXY"] == "http://egress.cluster.local:3128"
    assert sandbox_env["https_proxy"] == "https://egress.cluster.local:8443"
    assert sandbox_env["ALL_PROXY"] == "socks5://egress.cluster.local:1080"
    assert sandbox_env["NO_PROXY"] == "localhost,127.0.0.1,.svc"
    assert sandbox_env["no_proxy"] == "localhost"
    assert sandbox_env["SSL_CERT_FILE"] == "/etc/ssl/certs/ca-certificates.crt"
    assert sandbox_env["TZ"] == "UTC"
    assert sandbox_env["MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS"] == "240"
    for stripped in ("HTTPS_PROXY", "http_proxy", "all_proxy", "CUSTOM_API_SECRET", "MINDROOM_CUSTOM_EXTRA"):
        assert stripped not in sandbox_env
    sandbox_manifest_env = _load_startup_manifest(backend, worker_key=sandbox_key)["runtime_paths"]["process_env"]
    assert "MINDROOM_CUSTOM_EXTRA" not in sandbox_manifest_env
    assert sandbox_manifest_env["MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS"] == "240"
    assert "top-secret-value" not in json.dumps(sandbox_manifest_env)

    backend.ensure_worker(WorkerSpec(user_agent_key, private_agent_names=frozenset()), now=10.0)
    ordinary_body = apps_api.created_bodies[-1]
    ordinary_env = {
        entry["name"]: entry.get("value") for entry in ordinary_body["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    for key, value in extra_env.items():
        assert ordinary_env[key] == value
    ordinary_manifest_env = _load_startup_manifest(backend, worker_key=user_agent_key)["runtime_paths"]["process_env"]
    assert ordinary_manifest_env["MINDROOM_CUSTOM_EXTRA"] == "should-be-dropped-on-sandbox"


@pytest.mark.parametrize("raw_flag", [None, "false", "invalid", "true"])
def test_kubernetes_sandbox_mount_dir_respects_runtime_class_assertion(tmp_path: Path, raw_flag: str | None) -> None:
    """Only an affirmative override allows a pinned mount with a RuntimeClass; empty scratch always works."""
    storage_root = tmp_path / "storage"
    mount_dir = storage_root / "agents" / "general" / "workspace" / "scratch" / "job1"
    mount_dir.mkdir(parents=True)
    flag_env = "MINDROOM_KUBERNETES_WORKER_RUNTIME_CLASS_PRESERVES_INODES"
    user_agent_key = "v1:tenant-123:user_agent:@alice:example.org:general"
    runtime_paths = resolve_primary_runtime_paths(
        config_path=Path("config.yaml"),
        storage_path=storage_root,
        process_env={
            "MINDROOM_KUBERNETES_WORKER_IMAGE": "ghcr.io/mindroom-ai/mindroom:latest",
            "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME": "mindroom-storage",
            "MINDROOM_KUBERNETES_WORKER_RUNTIME_CLASS_NAME": "runc-overhead",
            **({flag_env: raw_flag} if raw_flag is not None else {}),
        },
    )
    config_from_env = KubernetesWorkerBackendConfig.from_runtime(runtime_paths)
    assert config_from_env.runtime_class_name == "runc-overhead"
    assert config_from_env.runtime_class_preserves_inodes is (raw_flag == "true")
    backend, apps_api, _core_api = _backend(
        runtime_paths=runtime_paths,
        runtime_class_name=config_from_env.runtime_class_name,
        runtime_class_preserves_inodes=config_from_env.runtime_class_preserves_inodes,
    )

    mounted_spec = WorkerSpec(
        named_worker_key(user_agent_key, "a" * 32),
        private_agent_names=frozenset(),
        state_scope_worker_key=user_agent_key,
        sandbox=WorkerSandboxConfig(mount_dir="scratch/job1"),
        mirror_grantable_credentials=False,
    )
    if raw_flag == "true":
        backend.ensure_worker(mounted_spec, now=10.0)
        manifest = _load_startup_manifest(backend, worker_key=mounted_spec.worker_key)
        assert manifest[STARTUP_MANIFEST_SANDBOX_MOUNT] == {
            "path": "/app/worker/agents/general/workspace/scratch/job1",
            "ino": mount_dir.stat().st_ino,
        }
        template = apps_api.created_bodies[0]["spec"]["template"]["spec"]
        assert template["runtimeClassName"] == "runc-overhead"
        assert flag_env not in {item["name"] for item in template["containers"][0]["env"]}
    else:
        with pytest.raises(WorkerBackendError, match=r"runc-overhead.*runtimeClassPreservesInodes=true"):
            backend.ensure_worker(mounted_spec, now=10.0)
        assert apps_api.created_bodies == []

    scratch_key = named_worker_key(user_agent_key, "b" * 32)
    scratch_spec = WorkerSpec(
        scratch_key,
        private_agent_names=frozenset(),
        state_scope_worker_key=user_agent_key,
        sandbox=WorkerSandboxConfig(),
        mirror_grantable_credentials=False,
    )
    backend.ensure_worker(scratch_spec, now=10.0)
    assert apps_api.created_bodies[-1]["spec"]["template"]["spec"]["runtimeClassName"] == "runc-overhead"
    assert STARTUP_MANIFEST_SANDBOX_MOUNT not in _load_startup_manifest(backend, worker_key=scratch_key)


def test_kubernetes_sandbox_startup_manifest_uses_minimal_allowlist(tmp_path: Path) -> None:
    """Sandbox startup_manifest.json excludes primary process_env and env_file_values; ordinary workers keep them."""
    storage_root = tmp_path / "storage"
    (storage_root / "agents" / "general" / "workspace").mkdir(parents=True)
    config_path = tmp_path / "config.yaml"
    config_path.write_text("models: {}\nagents: {}\n", encoding="utf-8")
    (tmp_path / ".env").write_text("MINDROOM_DEPLOY_KEY=env-file-secret\n", encoding="utf-8")
    runtime_paths = resolve_primary_runtime_paths(
        config_path=config_path,
        storage_path=storage_root,
        process_env={"MINDROOM_DEPLOY_KEY": "process-env-secret"},
    )
    assert runtime_paths.process_env["MINDROOM_DEPLOY_KEY"] == "process-env-secret"
    assert runtime_paths.env_file_values["MINDROOM_DEPLOY_KEY"] == "env-file-secret"

    backend, _apps_api, _core_api = _backend(
        runtime_paths=runtime_paths,
        extra_env={"MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS": "180"},
    )
    user_agent_key = "v1:tenant-123:user_agent:@alice:example.org:general"
    sandbox_key = named_worker_key(user_agent_key, "c" * 32)
    backend.ensure_worker(
        WorkerSpec(
            sandbox_key,
            private_agent_names=frozenset(),
            state_scope_worker_key=user_agent_key,
            sandbox=WorkerSandboxConfig(),
            mirror_grantable_credentials=False,
        ),
        now=10.0,
    )
    sandbox_manifest = _load_startup_manifest(backend, worker_key=sandbox_key)
    serialized_sandbox_manifest = json.dumps(sandbox_manifest)
    assert "MINDROOM_DEPLOY_KEY" not in serialized_sandbox_manifest
    assert "process-env-secret" not in serialized_sandbox_manifest
    assert "env-file-secret" not in serialized_sandbox_manifest
    assert sandbox_manifest["runtime_paths"]["env_file_values"] == {}
    sandbox_process_env = sandbox_manifest["runtime_paths"]["process_env"]
    assert sandbox_process_env["MINDROOM_SANDBOX_RUNNER_SUBPROCESS_TIMEOUT_SECONDS"] == "180"
    assert sandbox_process_env["MINDROOM_KUBERNETES_WORKER_STORAGE_SUBPATH_PREFIX"] == "workers"

    backend.ensure_worker(WorkerSpec(user_agent_key, private_agent_names=frozenset()), now=10.0)
    ordinary_manifest = _load_startup_manifest(backend, worker_key=user_agent_key)
    assert ordinary_manifest["runtime_paths"]["process_env"]["MINDROOM_DEPLOY_KEY"] == "process-env-secret"
    assert ordinary_manifest["runtime_paths"]["env_file_values"]["MINDROOM_DEPLOY_KEY"] == "env-file-secret"


def test_kubernetes_sandbox_omits_extra_containers_and_extra_volumes(tmp_path: Path) -> None:
    """Sandbox pods omit ordinary-worker extra_containers and extra_volumes, while ordinary pods preserve them."""
    storage_root = tmp_path / "storage"
    (storage_root / "agents" / "general" / "workspace").mkdir(parents=True)
    runtime_paths = resolve_primary_runtime_paths(config_path=Path("config.yaml"), storage_path=storage_root)
    backend, apps_api, _core_api = _backend(
        runtime_paths=runtime_paths,
        extra_containers=({"name": "sidecar-proxy", "image": "example.com/sidecar:1"},),
        extra_volumes=({"name": "sidecar-secret", "emptyDir": {}},),
    )
    user_agent_key = "v1:tenant-123:user_agent:@alice:example.org:general"
    sandbox_key = named_worker_key(user_agent_key, "d" * 32)
    backend.ensure_worker(
        WorkerSpec(
            sandbox_key,
            private_agent_names=frozenset(),
            state_scope_worker_key=user_agent_key,
            sandbox=WorkerSandboxConfig(),
            mirror_grantable_credentials=False,
        ),
        now=10.0,
    )
    sandbox_pod_spec = apps_api.created_bodies[-1]["spec"]["template"]["spec"]
    assert [container["name"] for container in sandbox_pod_spec["containers"]] == ["sandbox-runner"]
    assert [volume["name"] for volume in sandbox_pod_spec["volumes"]] == ["worker-storage", "worker-tmp"]

    backend.ensure_worker(WorkerSpec(user_agent_key, private_agent_names=frozenset()), now=10.0)
    ordinary_pod_spec = apps_api.created_bodies[-1]["spec"]["template"]["spec"]
    assert [container["name"] for container in ordinary_pod_spec["containers"]] == ["sandbox-runner", "sidecar-proxy"]
    assert [volume["name"] for volume in ordinary_pod_spec["volumes"]] == [
        "worker-storage",
        "worker-tmp",
        "sidecar-secret",
    ]


def test_kubernetes_sandbox_mounted_ready_cache_rechecks_rotated_mount_dir(tmp_path: Path) -> None:
    """Rotating or symlinking mount_dir invalidates the ready-worker cache instead of reusing a stale mount."""
    storage_root = tmp_path / "storage"
    workspace = storage_root / "agents" / "general" / "workspace"
    build_dir = workspace / "build"
    build_dir.mkdir(parents=True)
    original_ino = os.lstat(build_dir).st_ino

    runtime_paths = resolve_primary_runtime_paths(config_path=Path("config.yaml"), storage_path=storage_root)
    backend, apps_api, _core_api = _backend(runtime_paths=runtime_paths)
    user_agent_key = "v1:tenant-123:user_agent:@alice:example.org:general"
    sandbox_key = named_worker_key(user_agent_key, "e" * 32)
    spec = WorkerSpec(
        sandbox_key,
        private_agent_names=frozenset(),
        state_scope_worker_key=user_agent_key,
        sandbox=WorkerSandboxConfig(mount_dir="build"),
        mirror_grantable_credentials=False,
    )

    backend.ensure_worker(spec, now=10.0)
    assert len(apps_api.created_bodies) == 1
    first_template_hash = apps_api.created_bodies[-1]["metadata"]["annotations"][ANNOTATION_TEMPLATE_HASH]
    assert (
        _load_startup_manifest(backend, worker_key=sandbox_key)[STARTUP_MANIFEST_SANDBOX_MOUNT]["ino"] == original_ino
    )

    # Unchanged mount_dir still hits the ready-worker cache without re-applying the Deployment.
    backend.ensure_worker(spec, now=12.0)
    assert len(apps_api.created_bodies) == 1
    assert apps_api.deleted_names == []

    # Rotating build -> build-old and creating a new build changes the inode, invalidating the cache.
    rotated_dir = workspace / "build-old"
    build_dir.rename(rotated_dir)
    build_dir.mkdir()
    new_ino = os.lstat(build_dir).st_ino
    assert new_ino != original_ino

    backend.ensure_worker(spec, now=14.0)
    assert len(apps_api.created_bodies) == 2
    assert len(apps_api.deleted_names) == 1
    second_template_hash = apps_api.created_bodies[-1]["metadata"]["annotations"][ANNOTATION_TEMPLATE_HASH]
    assert second_template_hash != first_template_hash
    assert _load_startup_manifest(backend, worker_key=sandbox_key)[STARTUP_MANIFEST_SANDBOX_MOUNT]["ino"] == new_ino

    # Replacing mount_dir with a symlink fails closed instead of reusing the cached ready worker.
    build_dir.rmdir()
    build_dir.symlink_to(rotated_dir)
    with pytest.raises(WorkerBackendError, match="symlink"):
        backend.ensure_worker(spec, now=16.0)


@pytest.fixture
def auxiliary_touch_backend(tmp_path: Path) -> tuple[_KubernetesWorkerBackend, _FakeAppsApi, WorkerHandle]:
    """An auxiliary manager and an already-running scratch worker, with fake Kubernetes APIs."""
    paths = resolve_primary_runtime_paths(config_path=tmp_path / "config.yaml", storage_path=tmp_path / "primary")
    backend, apps, _ = _backend(runtime_paths=paths)
    backend.config = backend._resources.config = replace(
        backend.config,
        scratch_url_template="https://{worker}.scratch.example.org",
    )
    backend._maintenance_request_timeout = kubernetes_backend_module._NAMED_WORKER_REQUEST_TIMEOUT_SECONDS
    normal_key = "v1:default:user_agent:@alice:example.org:code"
    spec = WorkerSpec(
        named_worker_key(normal_key, "e" * 32),
        state_scope_worker_key=normal_key,
        sandbox=WorkerSandboxConfig(),
    )
    return backend, apps, backend.ensure_worker(spec)


@pytest.mark.parametrize("stage", ["read-error", "patch-error", "refresh", "replacement"])
def test_auxiliary_execute_keeps_runner_answer_through_idle_refresh(
    auxiliary_touch_backend: tuple[_KubernetesWorkerBackend, _FakeAppsApi, WorkerHandle],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    stage: str,
) -> None:
    """An outage during a settled request cannot replace its result or a typed tool failure."""
    backend, apps, handle = auxiliary_touch_backend
    deployment = apps.deployments[handle.worker_id]
    read, patch_annotations = apps.read_namespaced_deployment, apps.patch_namespaced_deployment
    requests: list[tuple[str, float | None]] = []

    def read_after_execute(*args: str, _request_timeout: float | None = None) -> object:
        requests.append(("read", _request_timeout))
        if stage == "read-error":
            msg = "Kubernetes outage detail that must not reach logs"
            raise RuntimeError(msg)
        return read(*args, _request_timeout=_request_timeout)

    def patch_after_execute(
        name: str,
        namespace: str,
        body: dict[str, Any],
        *,
        _request_timeout: float | None = None,
    ) -> object:
        requests.append(("patch", _request_timeout))
        if stage == "patch-error":
            msg = "Kubernetes outage detail that must not reach logs"
            raise RuntimeError(msg)
        assert body["metadata"]["uid"] == handle.incarnation
        return patch_annotations(name, namespace, body, _request_timeout=_request_timeout)

    def respond(_url: str, _payload: dict[str, object]) -> object:
        monkeypatch.setattr(apps, "read_namespaced_deployment", read_after_execute)
        monkeypatch.setattr(apps, "patch_namespaced_deployment", patch_after_execute)
        if stage == "replacement":
            deployment.metadata.uid = "replacement-uid"
        if stage == "patch-error":
            return {"ok": False, "failure_kind": "tool", "error": "runner refused the command"}
        return {"ok": True, "result": "runner output\n"}

    expected_error = (
        pytest.raises(RuntimeError, match=r"^runner refused the command$") if stage == "patch-error" else nullcontext()
    )
    with expected_error:
        result = execute_worker_proxy_request(
            config=WorkerProxyClientConfig(None, None, 5.0, 30, {}, False),
            request=_execute_request("shell", "run_shell_command"),
            credentials_manager=None,
            worker_target=None,
            worker_handle=handle,
            worker_manager=backend,
            client_factory=_recording_client_class(responder=respond),
            cancellation=WorkerCallCancellation(separate_runner_completion=True) if stage == "patch-error" else None,
        )
        assert result == "runner output\n"
    assert [method for method, _ in requests] == (
        ["read", "patch"] if stage in {"patch-error", "refresh"} else ["read"]
    )
    [read_budget, *patch_budget] = [budget for _, budget in requests]
    assert 0 < read_budget <= 5
    if patch_budget:
        assert 0 < patch_budget[0] < read_budget
    refreshed = kubernetes_resources_module.lifecycle_from_annotations(deployment.metadata.annotations, now=0)
    assert (refreshed.last_used_at > handle.last_used_at) is (stage == "refresh")
    assert handle.runner_worker_key is not None
    assert (worker_log_id(handle.runner_worker_key) in caplog.text) is stage.endswith("error")
    assert "Kubernetes outage detail" not in caplog.text


def test_auxiliary_touch_does_not_join_a_busy_worker_lock(
    auxiliary_touch_backend: tuple[_KubernetesWorkerBackend, _FakeAppsApi, WorkerHandle],
) -> None:
    """A stuck lifecycle operation must not delay idle refresh beyond its admission budget."""
    backend, apps, handle = auxiliary_touch_backend
    backend._maintenance_request_timeout = 0.05
    apps.read_names.clear()
    assert handle.runner_worker_key is not None
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        backend._worker_locks.for_key(handle.runner_worker_key),
        pytest.raises(AuxiliaryWorkerTouchError, match="lock is busy"),
    ):
        pool.submit(backend.touch_worker, handle.worker_key).result(timeout=1)
    assert not apps.read_names


def test_auxiliary_maintenance_skips_cleanup_after_a_failed_in_flight_refresh(
    auxiliary_touch_backend: tuple[_KubernetesWorkerBackend, _FakeAppsApi, WorkerHandle],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed activity write must not let the same maintenance pass stop a running command."""
    backend, apps, handle = auxiliary_touch_backend
    deployment = apps.deployments[handle.worker_id]
    deployment.metadata.annotations[kubernetes_resources_module._ANNOTATION_LAST_USED_AT] = str(
        handle.last_used_at - backend.config.named_worker_idle_timeout_seconds - 1,
    )
    patch = apps.patch_namespaced_deployment

    def fail_keepalive(
        name: str,
        namespace: str,
        body: dict[str, object],
        *,
        _request_timeout: float | None = None,
    ) -> object:
        if _request_timeout is not None:
            msg = "private cluster detail"
            raise RuntimeError(msg)
        return patch(name, namespace, body)

    monkeypatch.setattr(apps, "patch_namespaced_deployment", fail_keepalive)
    deferred: AuxiliaryWorkerTouchError | None = None
    with worker_call_in_flight(backend, handle.worker_key):
        try:
            maintain_leased_workers(backend, touch_live_workers=lambda _: None, held_worker_keys=frozenset())
        except AuxiliaryWorkerTouchError as exc:
            deferred = exc
    assert deployment.spec.replicas == 1
    assert deferred is not None
    assert str(deferred) == "Auxiliary worker idle refresh failed."
    assert deferred.__suppress_context__


@pytest.mark.parametrize("pin", [named_worker_key, subagent_worker_key], ids=["named", "child"])
def test_off_cluster_scratch_launch_has_no_primary_storage(
    tmp_path: Path,
    pin: Callable[[str, str], str],
) -> None:
    """Only a pinned empty sandbox may provision, with independent runner auth and no PVC or primary staging."""
    paths = resolve_primary_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "primary",
        process_env={
            "MINDROOM_KUBERNETES_WORKER_IMAGE": "example.org/worker:test",
            "MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "https://workers.example.org/{worker}",
        },
    )
    config = KubernetesWorkerBackendConfig.from_runtime(paths)
    backend, apps, core = _backend(
        runtime_paths=paths,
        tool_validation_snapshot={"shell": {"sentinel": "private-startup-snapshot"}},
    )
    backend.config = backend._resources.config = replace(
        config,
        storage_mount_path="/app/private-mount-sentinel",
        storage_subpath_prefix="private-prefix-sentinel",
        tmp_size_limit="512Mi",
        ephemeral_storage_request="128Mi",
        user_resources={"@identity-requester:example.org": {"limits": {"memory": "3Gi"}}},
    )
    normal_key = "v1:identity-tenant:user_agent:~@identity-requester:example.org:identity-agent"
    spec = WorkerSpec(
        pin(normal_key, "e" * 32),
        private_agent_names=frozenset({"identity-private"}),
        sandbox_agent_name="identity-sandbox-agent",
        state_scope_worker_key=normal_key,
        sandbox=WorkerSandboxConfig(),
        resource_profile="large" if pin is named_worker_key else None,
    )
    storage_root = paths.storage_root
    storage_before = storage_root.exists(), set(storage_root.rglob("*"))
    for denied in (
        _spec(_TEST_SCOPED_WORKER_KEY_A),
        _named_spec(),
        replace(spec, sandbox=WorkerSandboxConfig(mount_dir="repo")),
    ):
        with pytest.raises(WorkerBackendError, match="scratch"):
            backend.ensure_worker(denied, now=1)
    assert apps.deployments == core.services == core.secrets == {}
    handle = backend.ensure_worker(spec, now=1)
    worker_id = handle.worker_id
    assert handle.endpoint == f"https://workers.example.org/{worker_id}/api/sandbox-runner/execute"
    assert (storage_root.exists(), set(storage_root.rglob("*"))) == storage_before
    opaque_key = _assert_scratch_manifests(apps, core, paths, config, handle, spec)
    assert handle.worker_key == spec.worker_key
    with pytest.raises(WorkerBackendError, match="empty scratch"):
        backend.ensure_worker(replace(spec, sandbox=None), now=2)
    assert backend.ensure_worker(spec, now=2).incarnation == handle.incarnation
    assert len(apps.created_bodies) == 1
    if pin is named_worker_key:
        assert backend.has_named_worker(spec.worker_key)
    found = backend.get_worker(spec.worker_key, now=2)
    assert found is not None
    assert (found.worker_key, found.auth_token) == (spec.worker_key, handle.auth_token)
    touched = backend.touch_worker(spec.worker_key, now=3)
    assert touched is not None
    assert touched.last_used_at == 3
    [listed] = backend.list_workers(now=3)
    assert (listed.worker_id, listed.worker_key) == (worker_id, opaque_key)
    uid = apps.deployments[worker_id].metadata.uid
    failed = backend.record_failure(
        spec.worker_key,
        "private-command-and-output-sentinel",
        now=4,
        incarnation=handle.incarnation,
    )
    assert failed.status == "failed"
    assert failed.failure_count == 1
    assert "private-command-and-output-sentinel" not in json.dumps(apps.deployments[worker_id].metadata.annotations)
    backend.retire_worker(spec.worker_key)
    [delete] = apps.deleted_bodies
    assert delete == {"propagationPolicy": "Foreground", "preconditions": {"uid": uid}}
    assert apps.deleted_propagation_policies == [None]
    assert apps.deployments == core.services == core.secrets == {}


def _assert_scratch_manifests(
    apps: _FakeAppsApi,
    core: _FakeCoreApi,
    paths: RuntimePaths,
    config: KubernetesWorkerBackendConfig,
    handle: WorkerHandle,
    spec: WorkerSpec,
) -> str:
    manifest = apps.created_bodies[-1]
    pod = manifest["spec"]["template"]
    rendered = json.dumps([manifest, *core.created_bodies, *core.created_secret_bodies])
    for sentinel in (
        "identity-tenant",
        "identity-requester",
        "identity-agent",
        "identity-private",
        "identity-sandbox-agent",
        "private-startup-snapshot",
        "private-mount-sentinel",
        "private-prefix-sentinel",
        "e" * 32,
    ):
        assert sentinel not in rendered
    for metadata in (
        manifest["metadata"],
        core.created_bodies[0]["metadata"],
        core.created_secret_bodies[0]["metadata"],
    ):
        assert metadata["labels"]["mindroom.ai/off-cluster-scratch"] == "true"
        assert metadata["annotations"]["mindroom.ai/scratch-ttl-seconds"] == "14400"
    assert pod["spec"]["automountServiceAccountToken"] is False
    startup = pod["metadata"]["annotations"]["mindroom.ai/scratch-startup-manifest"]
    assert str(paths.config_path) not in startup
    snapshot = json.loads(startup)
    assert not snapshot["eager_setup_plugins"]
    assert not snapshot["tool_validation_snapshot"]
    runner = deserialize_runtime_paths(snapshot["runtime_paths"])
    opaque_key = manifest["metadata"]["annotations"][ANNOTATION_WORKER_KEY]
    assert handle.runner_worker_key == opaque_key == pod["metadata"]["annotations"][ANNOTATION_WORKER_KEY]
    assert runner.env_value("MINDROOM_SANDBOX_DEDICATED_WORKER_KEY") == opaque_key
    secret = core.created_secret_bodies[0]["stringData"]
    assert secret["MINDROOM_SANDBOX_PROXY_TOKEN"] == handle.auth_token != _TEST_AUTH_TOKEN
    [startup_mount] = (mount for mount in pod["spec"]["containers"][0]["volumeMounts"] if mount.get("readOnly"))
    assert sandbox_startup_manifest_path(runner.storage_root).parent == Path(startup_mount["mountPath"])
    [container] = pod["spec"]["containers"]
    limits = container["resources"]["limits"]
    assert limits["memory"] == (config.resources_for_profile("large")[1]["memory"] if spec.resource_profile else "3Gi")
    assert container["resources"]["requests"]["ephemeral-storage"] == limits["ephemeral-storage"] == "512Mi"
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    assert all("persistentVolumeClaim" not in volume for volume in pod["spec"]["volumes"])
    assert [v["emptyDir"] for v in pod["spec"]["volumes"] if "emptyDir" in v] == [
        {"medium": "Memory", "sizeLimit": "1Gi"},
        {"medium": "Memory", "sizeLimit": "512Mi"},
    ]
    return opaque_key


def test_scratch_runner_launch_keeps_descendant_diagnostics_out_of_container_logs(tmp_path: Path) -> None:
    """Execute the rendered launcher's shell with a runner that logs, spawns a child, and fails."""
    backend, apps, _ = _backend()
    backend.config = backend._resources.config = replace(
        backend.config,
        scratch_url_template="https://workers.example.org/{worker}",
    )
    key = "v1:test:user_agent:~@test:example.org:agent"
    backend.ensure_worker(WorkerSpec(named_worker_key(key, "a" * 32), sandbox=WorkerSandboxConfig()))
    [container] = apps.created_bodies[-1]["spec"]["template"]["spec"]["containers"]
    runner = tmp_path / "probe-runner"
    runner.write_text(
        "#!/bin/sh\nprintf 'framework-output-sentinel\\n'\n/bin/sh -c 'echo subprocess-error-sentinel >&2; exit 7'\n",
    )
    runner.chmod(0o700)
    # Skip Kubernetes' outer tini, and run its entry command against the test runner instead of the image's.
    command = [
        part.replace("/app/run-sandbox-runner.sh", shlex.quote(str(runner))) for part in container["command"][2:]
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=5)
    assert result.returncode == 7
    assert "framework-output-sentinel" not in result.stdout
    assert "subprocess-error-sentinel" not in result.stderr
    assert result.stdout == "Starting scratch runner\n"


def test_scratch_maintenance_after_restart(tmp_path: Path) -> None:
    """A fresh manager can retire legacy and abandoned workers without an identity map or rewriting legacy objects."""
    before, apps, core = _named_backend(tmp_path)
    config = replace(before.config, scratch_url_template="https://workers.example.org/{worker}")
    before.config = before._resources.config = config
    key = "v1:test:user_agent:~@test:example.org:agent"
    named = before.ensure_worker(WorkerSpec(named_worker_key(key, "e" * 32), sandbox=WorkerSandboxConfig()), now=1)
    local_child_key = subagent_worker_key(key, "d" * 32)
    child = before.ensure_worker(WorkerSpec(local_child_key, sandbox=WorkerSandboxConfig()), now=2)
    legacy_key = subagent_worker_key(key, "a" * 32)
    legacy_id = worker_id_for_key(f"scratch:{legacy_key}", prefix=config.name_prefix)
    body = deepcopy(apps.created_bodies[-1])
    body["metadata"]["name"] = legacy_id
    body["metadata"]["annotations"][ANNOTATION_WORKER_KEY] = legacy_key
    apps.create_namespaced_deployment(config.namespace, body)
    before._resources.apply_service(legacy_id, ssh=False)
    before._resources.apply_auth_secret(worker_key=legacy_key, worker_id=legacy_id)
    before.shutdown()

    after, _, _ = _named_backend(tmp_path, process_started_at=3)
    after.config = after._resources.config = config
    after._resources.apps_api, after._resources.core_api = apps, core
    assert (resumed := after.get_worker(local_child_key, now=3)) is not None
    assert (resumed.incarnation, resumed.auth_token) == (child.incarnation, child.auth_token)
    patch_count = len(apps.patched_bodies)
    assert {handle.worker_id for handle in after.maintain_workers(now=3).cleaned} == {named.worker_id, legacy_id}
    assert len(apps.patched_bodies) == patch_count
    assert set(apps.deployments) == set(core.services) == set(core.secrets) == {child.worker_id}


def test_off_cluster_scratch_startup_failure_does_not_persist_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Primary startup errors reach the caller, never the failed Deployment's persisted diagnostics."""
    backend, apps, _ = _backend(runtime_paths=resolve_primary_runtime_paths(storage_path=tmp_path, process_env={}))
    backend.config = backend._resources.config = replace(
        backend.config,
        scratch_url_template="https://workers.example.org/{worker}",
    )

    def unavailable(*_args: object, **_kwargs: object) -> Never:
        msg = "private-startup-path-sentinel"
        raise WorkerBackendError(msg)

    monkeypatch.setattr(backend._resources, "wait_for_ready", unavailable)
    key = "v1:test:user_agent:~@test:example.org:agent"
    with pytest.raises(WorkerBackendError, match="private-startup-path-sentinel"):
        backend.ensure_worker(WorkerSpec(named_worker_key(key, "a" * 32), sandbox=WorkerSandboxConfig()))
    [deployment] = apps.deployments.values()
    assert deployment.spec.replicas == 0
    assert "private-startup-path-sentinel" not in json.dumps(deployment.metadata.annotations)


@pytest.mark.parametrize(
    "template",
    [
        "http://{worker}.example.org",
        "https://a{worker}.example.org",
        "https://example.org/p{worker}",
        "https://login@example.org/{worker}",
        "https://{worker}.example.org/?q=1",
        "https://{worker}.example.org/#x",
        "https://{worker}.example.org:65536",
        "https://{worker}.example.org/../x",
        "https://{worker}.example.org//x",
        "https://{worker}.example.org/%2fx",
        "https://{worker}.example.org/{worker}",
        "https://example.org/",
        "https://example.org\\@other.example.org/{worker}",
    ],
)
def test_off_cluster_scratch_rejects_ambiguous_url_templates(template: str) -> None:
    """Only complete DNS labels and unambiguous path segments are substituted."""
    backend, _, _ = _backend()
    with pytest.raises(WorkerBackendError, match="HTTPS URL with one literal"):
        replace(backend.config, scratch_url_template=template)


def test_off_cluster_scratch_health_uses_same_https_prefix_without_redirects(monkeypatch: pytest.MonkeyPatch) -> None:
    """Health uses the runner's private route without reaching a redirect destination."""
    backend, _, _ = _backend()
    backend._resources.config = replace(backend.config, scratch_url_template="https://{worker}.example.org/gateway")
    urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        return httpx.Response(307, headers={"Location": "https://other.example.org/healthz"})

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client(transport=httpx.MockTransport(handler), **kwargs))
    with pytest.raises(WorkerBackendError, match="must not redirect"):
        type(backend._resources).read_worker_health(backend._resources, "example", timeout_seconds=1)
    assert urls == ["https://example.example.org/gateway/healthz"]
