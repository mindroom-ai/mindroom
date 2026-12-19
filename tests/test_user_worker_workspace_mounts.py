"""Lifecycle of private siblings sharing an ordinary requester worker."""

from __future__ import annotations

import errno
import os
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from stat import S_IMODE
from typing import TYPE_CHECKING

import pytest

from mindroom.config.runtime import load_config
from mindroom.config.worker_backend import WorkerBackendError
from mindroom.constants import resolve_primary_runtime_paths
from mindroom.private_storage import workspace_reservations
from mindroom.private_storage.private_instance_identity_store import (
    PRIVATE_INSTANCE_RECORD_FILENAME,
    private_instance_record_path,
    private_instances_for_agent,
)
from mindroom.requester_identity import agent_instances
from mindroom.runtime_resolution import resolve_agent_runtime
from mindroom.session_storage.agent_storage import create_session_storage, probe_agent_storage
from mindroom.tool_system.worker_routing import (
    build_requester_execution_identity,
    private_instance_scope_root_path,
    thread_worker_key,
)
from mindroom.workers.backends import legacy_state_root_mounts
from mindroom.workers.backends._dedicated_worker_common import plan_scoped_workspace_mounts, stable_json_digest
from mindroom.workers.backends.kubernetes_resources import (
    _ANNOTATION_WORKSPACE_SOURCES_HASH,
    ANNOTATION_TEMPLATE_HASH,
    ANNOTATION_WORKSPACE_TEMPLATE_HASH,
)
from mindroom.workers.models import WorkerSandboxConfig, WorkerSpec
from tests.test_docker_worker_backend import _backend as _docker_backend
from tests.test_kubernetes_worker_backend import _backend as _kubernetes_backend
from tests.test_kubernetes_worker_backend import _FakeApiError, _storage_mounts, _wire_fake_apis

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.runtime_resolution import ResolvedAgentRuntime
    from mindroom.workers.backends.kubernetes import _KubernetesWorkerBackend

_REQUESTER = "@alice:example.org"

_CONFIG = """\
agents:
  parent:
    display_name: Parent
    private: {per: user}
  child:
    display_name: Child
    private:
      per: user
      root: data/workspace
      template_dir: template
      knowledge: {path: docs}
  isolated:
    display_name: Isolated
    private: {per: user_agent}
models:
  default: {provider: openai, id: test-model}
"""


@pytest.fixture
def owner_backed_siblings(tmp_path: Path) -> tuple[RuntimePaths, Config, ResolvedAgentRuntime, ResolvedAgentRuntime]:
    """Materialize the parent but only resolve the child for the same requester."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(_CONFIG, encoding="utf-8")
    template = tmp_path / "template"
    template.mkdir()
    (template / "starter.md").write_text("Starter", encoding="utf-8")
    paths = resolve_primary_runtime_paths(config_path=config_path, storage_path=tmp_path / "storage", process_env={})
    config = load_config(paths)
    parent_identity = build_requester_execution_identity(
        agent_name="parent",
        runtime_paths=paths,
        requester_id=_REQUESTER,
    )
    child_identity = replace(parent_identity, agent_name="child")
    parent = resolve_agent_runtime("parent", config, paths, parent_identity, create=True, for_tools=True)
    child = resolve_agent_runtime("child", config, paths, child_identity)
    return paths, config, parent, child


@pytest.mark.parametrize("backend_kind", ["docker", "kubernetes"])
@pytest.mark.parametrize("link_replacement", [False, True], ids=["missing", "linked"])
def test_owner_backed_user_worker_survives_private_sibling_first_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner_backed_siblings: tuple[RuntimePaths, Config, ResolvedAgentRuntime, ResolvedAgentRuntime],
    backend_kind: str,
    link_replacement: bool,
) -> None:
    """The child's first primary materialization must not replace the worker running the parent."""
    paths, config, parent, child = owner_backed_siblings
    worker_key = parent.execution.worker_key
    assert worker_key is not None
    assert not child.workspace.root.exists()
    spec = WorkerSpec(worker_key)
    if backend_kind == "docker":
        backend, docker, _ = _docker_backend(
            monkeypatch,
            tmp_path,
            config_text=_CONFIG,
            runtime_paths=paths,
            storage_root=paths.storage_root,
        )
    else:
        backend, kube, _ = _kubernetes_backend(runtime_paths=paths)

    first = backend.ensure_worker(spec, now=10.0)
    child = resolve_agent_runtime(
        "child",
        config,
        paths,
        child.execution.execution_identity,
        create=True,
        for_tools=True,
    )
    assert child.execution.worker_key == worker_key
    assert (child.workspace.root / "starter.md").read_text(encoding="utf-8") == "Starter"
    second = backend.ensure_worker(spec, now=20.0)

    assert second.startup_count == first.startup_count
    child_target = f"/app/worker/{child.workspace.root.relative_to(paths.storage_root).as_posix()}"
    if backend_kind == "docker":
        assert len(docker.containers.run_calls) == 1
        assert f"{child.workspace.root}:{child_target}:rw" in docker.containers.run_calls[0]["volumes"]
    else:
        assert len(kube.created_bodies) == 1
        assert child_target in _storage_mounts(kube.created_bodies[0])

    # Restoring a path after a rename must not leave the worker attached to the old directory.
    moved = child.workspace.root.rename(tmp_path / "moved")
    if link_replacement:
        child.workspace.root.symlink_to(moved, target_is_directory=True)
    replacement = backend.ensure_worker(spec, now=30.0)
    assert replacement.startup_count == first.startup_count + 1
    if backend_kind == "docker":
        assert len(docker.containers.run_calls) == 2
        if link_replacement:
            assert all(child_target not in mount for mount in docker.containers.run_calls[-1]["volumes"])
    else:
        assert len(kube.created_bodies) == 2
        if link_replacement:
            assert child_target not in _storage_mounts(kube.created_bodies[-1])
    assert backend.ensure_worker(spec, now=40.0).startup_count == replacement.startup_count


@pytest.mark.parametrize("backend_kind", ["docker", "kubernetes"])
def test_cached_user_worker_prepares_sibling_after_owner_backfill(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner_backed_siblings: tuple[RuntimePaths, Config, ResolvedAgentRuntime, ResolvedAgentRuntime],
    backend_kind: str,
) -> None:
    """A nonprivate user worker may be warm when the matching primary owner is first recorded."""
    paths, _, parent, child = owner_backed_siblings
    worker_key = parent.execution.worker_key
    identity = parent.execution.execution_identity
    assert worker_key is not None
    assert identity is not None
    scope = private_instance_scope_root_path(paths.storage_root, worker_key)
    owner_record = private_instance_record_path(paths.storage_root, scope)
    owner_record.rename(scope / PRIVATE_INSTANCE_RECORD_FILENAME)
    config_text = _CONFIG.replace("agents:\n", "agents:\n  warmer: {display_name: Warmer, worker_scope: user}\n", 1)
    paths.config_path.write_text(config_text, encoding="utf-8")
    config = load_config(paths)
    warmer = resolve_agent_runtime(
        "warmer",
        config,
        paths,
        execution_identity=replace(identity, agent_name="warmer"),
        create=True,
        for_tools=True,
    )
    assert warmer.execution.worker_key == worker_key
    spec = WorkerSpec(worker_key)
    if backend_kind == "docker":
        backend, docker, _ = _docker_backend(
            monkeypatch,
            tmp_path,
            config_text=config_text,
            runtime_paths=paths,
            storage_root=paths.storage_root,
        )
    else:
        backend, kube, _ = _kubernetes_backend(runtime_paths=paths)

    first = backend.ensure_worker(spec, now=10.0)
    assert backend.ensure_worker(spec, now=15.0).incarnation == first.incarnation
    assert not owner_record.exists()
    assert not child.workspace.root.exists()

    resolve_agent_runtime("parent", config, paths, execution_identity=identity, create=True, for_tools=True)
    assert owner_record.is_file()
    assert backend.get_worker(worker_key, now=17.0) is not None
    assert not child.workspace.root.exists()

    ready = backend.ensure_worker(spec, now=20.0)
    assert child.workspace.root.is_dir()
    assert ready.startup_count == first.startup_count + 1
    for workspace in (parent.workspace.root, child.workspace.root):
        target = f"/app/worker/{workspace.relative_to(paths.storage_root).as_posix()}"
        if backend_kind == "docker":
            assert f"{workspace}:{target}:rw" in docker.containers.run_calls[-1]["volumes"]
        else:
            assert target in _storage_mounts(kube.created_bodies[-1])

    resolve_agent_runtime("child", config, paths, execution_identity=child.execution.execution_identity, create=True)
    assert (child.workspace.root / "starter.md").read_text(encoding="utf-8") == "Starter"
    assert backend.ensure_worker(spec, now=30.0).incarnation == ready.incarnation


@pytest.mark.parametrize("backend_kind", ["docker", "kubernetes"])
def test_uncreatable_private_workspace_does_not_block_a_sibling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner_backed_siblings: tuple[RuntimePaths, Config, ResolvedAgentRuntime, ResolvedAgentRuntime],
    backend_kind: str,
) -> None:
    """A workspace that cannot be prepared is omitted without blocking the other mounts."""
    paths, _, parent, child = owner_backed_siblings
    assert parent.execution.worker_key is not None
    child_root = child.workspace.root
    child_root.parent.mkdir(parents=True)
    read_only_parent = child_root.parent.stat()
    mkdir = os.mkdir

    def refuse_child(path: str | Path, mode: int = 0o777, *, dir_fd: int | None = None) -> None:
        if path == child_root.name and dir_fd is not None and os.path.samestat(os.fstat(dir_fd), read_only_parent):
            raise OSError(errno.EROFS, "Read-only file system", path)
        mkdir(path, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "mkdir", refuse_child)
    spec = WorkerSpec(parent.execution.worker_key)
    parent_target = f"/app/worker/{parent.workspace.root.relative_to(paths.storage_root).as_posix()}"
    child_target = f"/app/worker/{child_root.relative_to(paths.storage_root).as_posix()}"
    if backend_kind == "docker":
        backend, docker, _ = _docker_backend(
            monkeypatch,
            tmp_path,
            config_text=_CONFIG,
            runtime_paths=paths,
            storage_root=paths.storage_root,
        )
        assert backend.ensure_worker(spec, now=10.0).status == "ready"
        volumes = docker.containers.run_calls[0]["volumes"]
        assert f"{parent.workspace.root}:{parent_target}:rw" in volumes
        assert all(child_target not in mount for mount in volumes)
    else:
        backend, kube, _ = _kubernetes_backend(runtime_paths=paths)
        assert backend.ensure_worker(spec, now=10.0).status == "ready"
        mounts = _storage_mounts(kube.created_bodies[0])
        assert parent_target in mounts
        assert child_target not in mounts
    assert not child_root.exists()


def _startup_mount_inventory(
    paths: RuntimePaths,
    monkeypatch: pytest.MonkeyPatch,
    backend: _KubernetesWorkerBackend,
) -> None:
    startup_paths = replace(paths, process_env={**paths.process_env, "MINDROOM_WORKER_BACKEND": "kubernetes"})
    monkeypatch.setattr(
        legacy_state_root_mounts,
        "standalone_resource_manager",
        lambda _: backend._resources,
    )
    legacy_state_root_mounts.retire_state_root_worker_mounts(startup_paths)


@pytest.mark.parametrize("restored_by", ["thread-worker", "primary"])
def test_startup_preserves_drift_when_a_shared_source_is_restored(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner_backed_siblings: tuple[RuntimePaths, Config, ResolvedAgentRuntime, ResolvedAgentRuntime],
    restored_by: str,
) -> None:
    """A new thread worker or first Files write must not mask drift on a surviving legacy pod."""
    paths, config, parent, child = owner_backed_siblings
    scope_key = parent.execution.worker_key
    assert scope_key is not None
    thread = WorkerSpec(thread_worker_key(scope_key, "!room:example.org", "$thread"), state_scope_worker_key=scope_key)
    spec = WorkerSpec(scope_key) if restored_by == "thread-worker" else thread
    old_manager, kube, core = _kubernetes_backend(runtime_paths=paths)
    first = old_manager.ensure_worker(spec, now=10.0)
    kube.deployments[first.worker_id].metadata.annotations.pop(_ANNOTATION_WORKSPACE_SOURCES_HASH)
    old_manager.shutdown()
    child.workspace.root.rename(tmp_path / "moved")

    new_manager, _, _ = _kubernetes_backend(runtime_paths=paths)
    _wire_fake_apis(new_manager, kube, core)
    kube.read_names.clear()
    kube.patched_bodies.clear()
    _startup_mount_inventory(paths, monkeypatch, new_manager)
    assert kube.read_names == [first.worker_id]
    [(patched_id, patch_body)] = kube.patched_bodies
    assert patched_id == first.worker_id
    assert set(patch_body) == {"metadata"}
    assert not child.workspace.root.exists()
    if restored_by == "thread-worker":
        assert new_manager.ensure_worker(thread, now=15.0).status == "ready"
    else:
        resolve_agent_runtime("child", config, paths, child.execution.execution_identity, create=True)
    assert child.workspace.root.is_dir()

    reapplied = new_manager.ensure_worker(spec, now=20.0)
    assert reapplied.incarnation != first.incarnation
    assert reapplied.startup_count == first.startup_count + 1
    assert kube.deleted_names == [first.worker_id]


@pytest.mark.parametrize("method", ["read_namespaced_deployment", "patch_namespaced_deployment"])
def test_startup_workspace_baseline_fails_closed_on_kubernetes_errors(
    monkeypatch: pytest.MonkeyPatch,
    owner_backed_siblings: tuple[RuntimePaths, Config, ResolvedAgentRuntime, ResolvedAgentRuntime],
    method: str,
) -> None:
    """An inventory that cannot fingerprint an eligible running Deployment must fail startup."""
    paths, _, parent, _ = owner_backed_siblings
    assert parent.execution.worker_key is not None
    backend, kube, _ = _kubernetes_backend(runtime_paths=paths)
    first = backend.ensure_worker(WorkerSpec(parent.execution.worker_key), now=10.0)
    kube.deployments[first.worker_id].metadata.annotations.pop(_ANNOTATION_WORKSPACE_SOURCES_HASH)

    def unavailable(*_args: object, **kwargs: object) -> None:
        assert kwargs["_request_timeout"] == legacy_state_root_mounts._REQUEST_TIMEOUT_SECONDS
        raise _FakeApiError(503)

    monkeypatch.setattr(kube, method, unavailable)
    with pytest.raises(_FakeApiError, match="503"):
        _startup_mount_inventory(paths, monkeypatch, backend)


@pytest.mark.parametrize("stopped", [False, True], ids=["unexpected-live", "stopped"])
def test_ensure_does_not_adopt_an_unstamped_live_bind(
    monkeypatch: pytest.MonkeyPatch,
    owner_backed_siblings: tuple[RuntimePaths, Config, ResolvedAgentRuntime, ResolvedAgentRuntime],
    *,
    stopped: bool,
) -> None:
    """A stopped Deployment has no live bind to adopt, unlike an unexpectedly unstamped running one."""
    paths, _, parent, _ = owner_backed_siblings
    assert parent.execution.worker_key is not None
    spec = WorkerSpec(parent.execution.worker_key)
    old_manager, kube, core = _kubernetes_backend(runtime_paths=paths)
    first = old_manager.ensure_worker(spec, now=10.0)
    deployment = kube.deployments[first.worker_id]
    deployment.metadata.annotations.pop(_ANNOTATION_WORKSPACE_SOURCES_HASH)
    old_manager.shutdown()

    new_manager, _, _ = _kubernetes_backend(runtime_paths=paths)
    _wire_fake_apis(new_manager, kube, core)
    if stopped:
        deployment.spec.replicas = deployment.status.ready_replicas = 0
        kube.read_names.clear()
        kube.patched_bodies.clear()
        _startup_mount_inventory(paths, monkeypatch, new_manager)
        assert not kube.read_names
        assert not kube.patched_bodies

    reapplied = new_manager.ensure_worker(spec, now=20.0)
    assert (reapplied.incarnation == first.incarnation) is stopped
    assert kube.deleted_names == ([] if stopped else [first.worker_id])


@pytest.mark.parametrize("source", ["unchanged", "missing", "missing-retry", "changed-root-revert"])
def test_kubernetes_manager_adopts_a_legacy_user_deployment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    owner_backed_siblings: tuple[RuntimePaths, Config, ResolvedAgentRuntime, ResolvedAgentRuntime],
    source: str,
) -> None:
    """Reapply the pre-upgrade template hash without losing either a live pod or real mount drift."""
    paths, config, parent, child = owner_backed_siblings
    resolve_agent_runtime("child", config, paths, child.execution.execution_identity, create=True)
    assert parent.execution.worker_key is not None
    spec = WorkerSpec(parent.execution.worker_key)
    old_manager, kube, core = _kubernetes_backend(runtime_paths=paths)
    first = old_manager.ensure_worker(spec, now=10.0)
    body = kube.created_bodies[0]
    legacy_hash = stable_json_digest(body["spec"]["template"])
    annotations = kube.deployments[first.worker_id].metadata.annotations
    annotations[ANNOTATION_TEMPLATE_HASH] = annotations[ANNOTATION_WORKSPACE_TEMPLATE_HASH] = legacy_hash
    annotations.pop(_ANNOTATION_WORKSPACE_SOURCES_HASH, None)
    old_manager.shutdown()
    missing = source in {"missing", "missing-retry"}
    if missing:
        child.workspace.root.rename(tmp_path / "moved")

    changed_root = source == "changed-root-revert"
    if changed_root:
        paths.config_path.write_text(_CONFIG.replace("data/workspace", "changed/workspace"), encoding="utf-8")
    new_manager, _, _ = _kubernetes_backend(runtime_paths=paths)
    _wire_fake_apis(new_manager, kube, core)
    _startup_mount_inventory(paths, monkeypatch, new_manager)
    if source in {"missing-retry", "changed-root-revert"}:

        def fail_delete(*_args: object, **_kwargs: object) -> None:
            raise _FakeApiError(503)

        with monkeypatch.context() as patch:
            patch.setattr(kube, "delete_namespaced_deployment", fail_delete)
            with pytest.raises(WorkerBackendError, match="503"):
                new_manager.ensure_worker(spec, now=15.0)
        if changed_root:
            paths.config_path.write_text(_CONFIG, encoding="utf-8")
        else:
            assert child.workspace.root.is_dir(), "the pathname already exists when a new manager retries"
        new_manager.shutdown()
        new_manager, _, _ = _kubernetes_backend(runtime_paths=paths)
        _wire_fake_apis(new_manager, kube, core)
        kube.read_names.clear()
        kube.patched_bodies.clear()
        _startup_mount_inventory(paths, monkeypatch, new_manager)
        assert not kube.read_names
        assert not kube.patched_bodies
    reapplied = new_manager.ensure_worker(spec, now=20.0)

    assert reapplied.startup_count == first.startup_count + int(missing)
    assert (reapplied.incarnation != first.incarnation) == missing
    assert kube.deleted_names == ([first.worker_id] if missing else [])
    actual = kube.deployments[first.worker_id].metadata.annotations
    assert actual[ANNOTATION_TEMPLATE_HASH] == actual[ANNOTATION_WORKSPACE_TEMPLATE_HASH] == legacy_hash
    assert _ANNOTATION_WORKSPACE_SOURCES_HASH in actual


@pytest.mark.parametrize("first", ["mount", "workspace-activation", "state-activation", "raced-activation"])
def test_mount_preparation_is_not_private_instance_activation(
    monkeypatch: pytest.MonkeyPatch,
    owner_backed_siblings: tuple[RuntimePaths, Config, ResolvedAgentRuntime, ResolvedAgentRuntime],
    first: str,
) -> None:
    """Discovery tracks primary materialization, not mount planning or files a worker writes."""
    paths, config, parent, child = owner_backed_siblings
    worker_key = parent.execution.worker_key
    identity = child.execution.execution_identity
    assert worker_key is not None
    assert identity is not None
    workspace = child.workspace.root
    scope = private_instance_scope_root_path(paths.storage_root, worker_key)
    plan = partial(
        plan_scoped_workspace_mounts,
        local_shared_storage_root=paths.storage_root,
        worker_visible_shared_storage_root=Path("/app/worker"),
        private_agent_names=None,
        resolved_agent_policies=config.get_agent_policies(),
    )
    assert plan(worker_key=worker_key, create_shared=True, sandbox=WorkerSandboxConfig()) == ()
    assert tuple(mount.local_path for mount in plan(worker_key=worker_key)) == (parent.workspace.root,)
    assert not workspace.exists()

    setup_first = first in {"workspace-activation", "raced-activation"}
    if first == "raced-activation":
        lock = workspace_reservations.private_instance_lock

        @contextmanager
        def prepare_before_lock(base: Path) -> Iterator[None]:
            # The primary saw a missing path, but the worker gets the existing lock first.
            plan(worker_key=worker_key, create_shared=True)
            assert agent_instances(config, paths, ["child"]) == []
            with lock(base):
                yield

        monkeypatch.setattr(workspace_reservations, "private_instance_lock", prepare_before_lock)
    if setup_first:
        resolve_agent_runtime("child", config, paths, identity, create=True)
    mounts = plan(worker_key=worker_key, create_shared=True)
    assert {mount.local_path for mount in mounts} == {workspace, parent.workspace.root}
    assert S_IMODE(workspace.stat().st_mode) == 0o700
    assert not (scope / "isolated").exists()
    assert not child.state_root.exists()
    assert plan(worker_key=worker_key.replace("alice", "bob"), create_shared=True) == ()
    assert (workspace / "starter.md").exists() == setup_first
    (workspace / "worker.txt").write_text("from worker", encoding="utf-8")

    if not setup_first:
        resolve_agent_runtime("child", config, paths, identity, create=False)
        assert not (workspace / "knowledge").exists()
        assert private_instances_for_agent(paths.storage_root, "child", "user") == ()
        assert agent_instances(config, paths, ["child"]) == []
    else:
        assert agent_instances(config, paths, ["child"]) == [("child", _REQUESTER)]
    assert probe_agent_storage("child", config, paths, identity) is None

    if first == "state-activation":
        create_session_storage("child", config, paths, identity)
        assert agent_instances(config, paths, ["child"]) == [("child", _REQUESTER)]
        resolve_agent_runtime("child", config, paths, identity, create=False)
        assert not (workspace / "knowledge").exists()
    resolve_agent_runtime("child", config, paths, identity, create=True)
    # For workspace-only use, a state root cannot mask a stale reservation in discovery.
    assert child.state_root.exists() == (first == "state-activation")
    assert agent_instances(config, paths, ["child"]) == [("child", _REQUESTER)]
    assert (workspace / "starter.md").read_text(encoding="utf-8") == "Starter"
    assert (workspace / "worker.txt").read_text(encoding="utf-8") == "from worker"
    assert (workspace / "knowledge").is_dir()
