"""Lifecycle tests for disposable off-cluster Kubernetes workers."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.config.worker_backend import WorkerBackendError
from mindroom.tool_system.worker_routing import subagent_worker_key
from mindroom.workers.models import WorkerSandboxConfig, WorkerSpec
from tests.test_kubernetes_worker_backend import _FakeApiError, _named_backend, _wire_fake_apis

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.workers.backends.kubernetes import _KubernetesWorkerBackend
    from mindroom.workers.models import WorkerHandle
    from tests.test_kubernetes_worker_backend import _FakeAppsApi, _FakeCoreApi

_SCOPE = "v1:test:user_agent:~@test:example.org:agent"


def _restarted_scratch_backend(
    tmp_path: Path,
    worker_limit: int,
    *,
    legacy: bool = False,
) -> tuple[_KubernetesWorkerBackend, _FakeAppsApi, _FakeCoreApi, WorkerSpec, WorkerHandle]:
    before, apps, core = _named_backend(tmp_path)
    config = replace(
        before.config,
        scratch_url_template="https://workers.example.org/{worker}",
        named_workers_max=worker_limit,
        ready_timeout_seconds=0.1,
    )
    before.config = before._resources.config = config
    before.named_workers_max = config.named_workers_max
    spec = WorkerSpec(subagent_worker_key(_SCOPE, "a" * 32), sandbox=WorkerSandboxConfig())
    with pytest.MonkeyPatch.context() as patch:
        if legacy:
            # Render the old wire identity through the real scratch resource builders, including its token hash.
            patch.setattr(before, "_backend_key", lambda key: key)
        paused = before.ensure_worker(spec, now=1)
    before.shutdown()

    after, _, _ = _named_backend(tmp_path, process_started_at=2)
    after.config = after._resources.config = config
    after.named_workers_max = config.named_workers_max
    if not legacy:
        after.auth_token = after._resources.auth_token = "new-test-token"  # noqa: S105
    _wire_fake_apis(after, apps, core)
    return after, apps, core, spec, paused


@pytest.mark.parametrize(
    ("worker_limit", "legacy"),
    [(1, False), (16, False), (1, True)],
    ids=["mindroom-quota", "namespace-quota", "same-token-upgrade"],
)
def test_scratch_child_resumes_at_quota_after_upgrade_or_rotation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    worker_limit: int,
    legacy: bool,
) -> None:
    """A recent paused child can resume without an extra slot or waiting for expiry."""
    after, apps, core, spec, paused = _restarted_scratch_backend(tmp_path, worker_limit, legacy=legacy)
    create = apps.create_namespaced_deployment

    def create_with_pod_quota(namespace: str, body: dict[str, object]) -> object:
        occupied = any(deployment.spec.replicas for deployment in apps.deployments.values())
        deployment = create(namespace, body)
        if occupied:
            # The Deployment API accepts the object even when the namespace cannot admit its pod.
            deployment.status.ready_replicas = 0
        return deployment

    monkeypatch.setattr(apps, "create_namespaced_deployment", create_with_pod_quota)
    resumed = after.ensure_worker(spec, now=2)

    assert resumed.status == "ready"
    assert resumed.worker_key == paused.worker_key
    assert resumed.auth_token != paused.auth_token
    assert resumed.incarnation != paused.incarnation
    assert set(apps.deployments) == set(core.services) == set(core.secrets) == {resumed.worker_id}
    if worker_limit == 1:
        other = replace(spec, worker_key=subagent_worker_key(_SCOPE, "b" * 32))
        with pytest.raises(WorkerBackendError, match="limit of 1 ephemeral"):
            after.ensure_worker(other, now=3)
        assert set(apps.deployments) == {resumed.worker_id}


@pytest.mark.usefixtures("library_logging")
def test_failed_scratch_retirement_counts_toward_quota_and_can_be_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An unrelated deletion failure cannot block a free slot or let later starts oversubscribe it."""
    after, apps, core, spec, old = _restarted_scratch_backend(tmp_path, 2)
    other = replace(spec, worker_key=subagent_worker_key(_SCOPE, "b" * 32))

    def fail_service_delete(name: str, _namespace: str) -> None:
        assert name == old.worker_id
        error = _FakeApiError(503)
        error.args += ("private Service error sentinel",)
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(core, "delete_namespaced_service", fail_service_delete)
        resumed = after.ensure_worker(spec, now=2)
        with pytest.raises(WorkerBackendError, match="limit of 2 ephemeral"):
            after.ensure_worker(other, now=3)
        assert set(apps.deployments) == {old.worker_id, resumed.worker_id}
    assert "could not be retired" in caplog.text
    assert "private Service error sentinel" not in caplog.text

    started = after.ensure_worker(other, now=4)
    assert set(apps.deployments) == set(core.services) == set(core.secrets) == {resumed.worker_id, started.worker_id}
