"""Lifecycle of private siblings sharing an ordinary requester worker."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from pathlib import Path
from stat import S_IMODE
from typing import TYPE_CHECKING

import pytest

from mindroom.config.runtime import load_config
from mindroom.constants import resolve_primary_runtime_paths
from mindroom.private_storage.private_instance_identity_store import (
    ensure_private_instance_anchor,
    private_instances_for_agent,
)
from mindroom.requester_identity import agent_instances
from mindroom.runtime_resolution import record_private_instance_owner, resolve_agent_runtime
from mindroom.session_storage.agent_storage import create_session_storage, probe_agent_storage
from mindroom.tool_system.worker_routing import build_requester_execution_identity, private_instance_scope_root_path
from mindroom.workers.backends._dedicated_worker_common import plan_scoped_workspace_mounts
from mindroom.workers.models import WorkerSandboxConfig, WorkerSpec
from tests.test_docker_worker_backend import _backend as _docker_backend
from tests.test_kubernetes_worker_backend import _backend as _kubernetes_backend
from tests.test_kubernetes_worker_backend import _storage_mounts

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.runtime_resolution import ResolvedAgentRuntime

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


@pytest.mark.parametrize("first", ["mount", "workspace-activation", "state-activation"])
def test_mount_preparation_is_not_private_instance_activation(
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

    if first == "workspace-activation":
        # Pause after claiming the actual leaf under the identity lock, before scaffolding it.
        owner = record_private_instance_owner("child", child.execution, paths)
        assert owner is not None
        ensure_private_instance_anchor(
            paths.storage_root,
            owner,
            "child",
            workspace=workspace.relative_to(scope / "child").as_posix(),
        )
        assert workspace.is_dir()
    mounts = plan(worker_key=worker_key, create_shared=True)
    assert {mount.local_path for mount in mounts} == {workspace, parent.workspace.root}
    assert S_IMODE(workspace.stat().st_mode) == 0o700
    assert not (scope / "isolated").exists()
    assert not child.state_root.exists()
    assert plan(worker_key=worker_key.replace("alice", "bob"), create_shared=True) == ()
    assert not (workspace / "starter.md").exists()
    (workspace / "worker.txt").write_text("from worker", encoding="utf-8")

    if first != "workspace-activation":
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
