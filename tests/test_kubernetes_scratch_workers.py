"""Lifecycle tests for disposable off-cluster Kubernetes workers."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from mindroom.config.worker_backend import WorkerBackendError
from mindroom.tool_system.worker_routing import subagent_worker_key
from mindroom.workers.models import WorkerSandboxConfig, WorkerSpec
from tests.test_kubernetes_worker_backend import _named_backend, _wire_fake_apis

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("worker_limit", [1, 16], ids=["mindroom-quota", "namespace-quota"])
def test_scratch_child_resumes_at_quota_after_runner_auth_rotation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    worker_limit: int,
) -> None:
    """A recent paused child can resume without an extra slot or waiting for expiry."""
    before, apps, core = _named_backend(tmp_path)
    config = replace(
        before.config,
        scratch_url_template="https://workers.example.org/{worker}",
        named_workers_max=worker_limit,
        ready_timeout_seconds=0.1,
    )
    before.config = before._resources.config = config
    before.named_workers_max = config.named_workers_max
    scope = "v1:test:user_agent:~@test:example.org:agent"
    spec = WorkerSpec(subagent_worker_key(scope, "a" * 32), sandbox=WorkerSandboxConfig())
    paused = before.ensure_worker(spec, now=1)
    before.shutdown()

    after, _, _ = _named_backend(tmp_path, process_started_at=2)
    after.config = after._resources.config = config
    after.named_workers_max = config.named_workers_max
    after.auth_token = after._resources.auth_token = "new-test-token"  # noqa: S105
    _wire_fake_apis(after, apps, core)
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
        other = replace(spec, worker_key=subagent_worker_key(scope, "b" * 32))
        with pytest.raises(WorkerBackendError, match="limit of 1 ephemeral"):
            after.ensure_worker(other, now=3)
        assert set(apps.deployments) == {resumed.worker_id}
