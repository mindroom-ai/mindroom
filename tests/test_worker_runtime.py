"""Tests for the primary worker manager, its identity, and the launch config dedicated workers use."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from mindroom import yaml_io
from mindroom.config.main import Config
from mindroom.config.worker_backend import WorkerBackendError
from mindroom.constants import RuntimePaths, resolve_runtime_paths
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.sandbox_proxy import runner_config_snapshot
from mindroom.tool_system.settings import serialize_tool_validation_snapshot
from mindroom.workers import runtime as workers_runtime_module
from mindroom.workers.backends.kubernetes import configure_kubernetes_worker_backend
from mindroom.workers.models import ConfiguredWorkerBackend

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@pytest.fixture(autouse=True)
def _reset_worker_launch_config() -> Iterator[None]:
    """Isolate the process-local launch dedicated workers derived."""
    workers_runtime_module.reset_worker_launch_config()
    yield
    workers_runtime_module.reset_worker_launch_config()


@pytest.fixture
def _fresh_primary_worker_manager() -> Iterator[None]:
    """Drop the primary worker manager a test publishes into the process-wide slot."""
    workers_runtime_module.reset_primary_worker_manager()
    yield
    workers_runtime_module.reset_primary_worker_manager()


def _runtime_paths(tmp_path: Path) -> RuntimePaths:
    """Return a runtime path set rooted under one pytest temp directory."""
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )


def test_dedicated_launch_config_is_independent_of_ai_policy() -> None:
    """A policy edit must not change the Docker launch identity or its startup config."""
    config = Config.model_validate({"ai_policy": {"default": "any", "purposes": {"summary": ["local"]}}})
    edited = config.model_copy(deep=True)
    assert edited.ai_policy is not None
    edited.ai_policy.purposes["summary"] = []

    before = workers_runtime_module._build_worker_launch_config(config, tool_validation_snapshot={})
    after = workers_runtime_module._build_worker_launch_config(edited, tool_validation_snapshot={})

    assert before.digest == after.digest
    assert before.config_data == after.config_data
    assert "ai_policy" not in before.config_data


@pytest.mark.parametrize("backend", ["static_runner", "kubernetes", "docker"])
def test_runner_config_snapshot_includes_only_enabled_ai_policy(tmp_path: Path, backend: str) -> None:
    """Null policy is never sent; Docker gets only policy, not untranslated primary paths."""
    paths = replace(_runtime_paths(tmp_path), process_env={"MINDROOM_WORKER_BACKEND": backend})
    authored = "agents:\n  code:\n    display_name: Code\n"
    off = Config.model_validate(yaml_io.safe_load(authored + "ai_policy: null\n"))
    on = Config.model_validate(yaml_io.safe_load(authored + "ai_policy:\n  default: []\n"))
    before = runner_config_snapshot(paths, off)
    after = runner_config_snapshot(paths, on)

    assert after is not None
    assert after["ai_policy"] == {"default": []}
    if backend == "docker":
        assert before is None
        assert set(after) == {"ai_policy"}
    else:
        assert before is not None
        assert "ai_policy" not in before
        assert after == {**before, "ai_policy": {"default": []}}


def test_duplicate_worker_manager_build_is_immediately_disposable() -> None:
    """A losing same-signature build does not wait for application shutdown."""
    signature = ("test", "same")
    active_manager = MagicMock()
    duplicate_manager = MagicMock()
    active = workers_runtime_module._WorkerManagerEntry(active_manager, signature)
    previous_active = workers_runtime_module._PRIMARY_WORKER_MANAGER_ENTRIES
    previous_retired = workers_runtime_module._RETIRED_PRIMARY_WORKER_MANAGER_ENTRIES
    previous_building = workers_runtime_module._PRIMARY_WORKER_MANAGER_BUILDING_SIGNATURES
    try:
        workers_runtime_module._PRIMARY_WORKER_MANAGER_ENTRIES = {False: active}
        workers_runtime_module._RETIRED_PRIMARY_WORKER_MANAGER_ENTRIES = []
        workers_runtime_module._PRIMARY_WORKER_MANAGER_BUILDING_SIGNATURES = {(False, signature)}

        published = workers_runtime_module._publish_primary_worker_manager_build(
            duplicate_manager,
            (False, signature),
            acquisition_epoch=workers_runtime_module._PRIMARY_WORKER_MANAGER_EPOCH,
        )

        assert published == (active, [duplicate_manager])
        assert workers_runtime_module._RETIRED_PRIMARY_WORKER_MANAGER_ENTRIES == []
    finally:
        workers_runtime_module._PRIMARY_WORKER_MANAGER_ENTRIES = previous_active
        workers_runtime_module._RETIRED_PRIMARY_WORKER_MANAGER_ENTRIES = previous_retired
        workers_runtime_module._PRIMARY_WORKER_MANAGER_BUILDING_SIGNATURES = previous_building


def test_dedicated_worker_validation_snapshot_is_the_applied_config_s_registry(tmp_path: Path) -> None:
    """Workers start from the validation view of the tools the applied config can build, its MCP servers included."""
    runtime_paths = _runtime_paths(tmp_path)
    runtime_config = Config(mcp_servers={"alpha": {"transport": "stdio", "command": "alpha-server"}})

    snapshot = workers_runtime_module._serialized_dedicated_worker_validation_snapshot(
        runtime_paths,
        runtime_config=runtime_config,
    )

    assert snapshot == serialize_tool_validation_snapshot(
        config_plugins(runtime_config, runtime_paths).tools.validation_snapshot,
    )
    assert "mcp_alpha" in snapshot
    assert "shell" in snapshot


def test_dedicated_worker_validation_snapshot_tolerates_a_plugin_that_does_not_load(tmp_path: Path) -> None:
    """A configured plugin the primary could not load leaves the snapshot buildable, without its tools."""
    runtime_paths = _runtime_paths(tmp_path)
    runtime_config = Config(plugins=[{"path": "plugins/broken"}])

    snapshot = workers_runtime_module._serialized_dedicated_worker_validation_snapshot(
        runtime_paths,
        runtime_config=runtime_config,
    )

    assert "shell" in snapshot


def _configure_once(monkeypatch: pytest.MonkeyPatch, build: MagicMock) -> MagicMock:
    """Serve the proxy settings and one reading of the backend's settings that builds through ``build``."""
    monkeypatch.setattr(
        "mindroom.workers.runtime.sandbox_proxy_config",
        lambda _paths: MagicMock(proxy_url="http://worker.test", proxy_token="worker-token"),  # noqa: S106
    )
    configure = MagicMock(
        return_value=ConfiguredWorkerBackend(signature=("signature",), cleanup_signature=("cleanup",), build=build),
    )
    monkeypatch.setattr(workers_runtime_module, "_configure_primary_worker_backend", configure)
    return configure


@pytest.mark.usefixtures("_fresh_primary_worker_manager")
def test_configured_primary_worker_manager_lease_uses_backend_settings_only(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Lifecycle and cleanup lease the primary manager from one reading of the backend settings, never a config."""
    runtime_paths = _runtime_paths(tmp_path)
    expected = MagicMock()
    build = MagicMock(return_value=expected)
    configure = _configure_once(monkeypatch, build)

    lease = workers_runtime_module.lease_configured_primary_worker_manager(runtime_paths)

    assert lease is not None
    with lease as manager:
        assert manager is expected
    configure.assert_called_once_with(
        runtime_paths,
        proxy_url="http://worker.test",
        proxy_token="worker-token",  # noqa: S106
    )
    build.assert_called_once()


def test_configured_primary_worker_manager_identity_uses_the_lease_signature_without_constructing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A reload can compare one committed worker identity without publishing a manager."""
    runtime_paths = _runtime_paths(tmp_path)
    build = MagicMock()
    configure = _configure_once(monkeypatch, build)

    identity = workers_runtime_module.configured_primary_worker_manager_identity(runtime_paths)

    assert identity == "645b967075b7e04dcf2484456e24e777ae602b20c0bf8b0414bd06d9aaffaed6"
    assert configure.call_args.args == (runtime_paths,)
    build.assert_not_called()


@pytest.mark.usefixtures("_fresh_primary_worker_manager")
def test_configured_worker_lease_requires_the_current_durable_backend_identity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Historical backends fail closed instead of being reconstructed from durable state."""
    runtime_paths = _runtime_paths(tmp_path)
    manager = MagicMock()
    _configure_once(monkeypatch, MagicMock(return_value=manager))
    first = workers_runtime_module.lease_configured_primary_worker_manager(runtime_paths)
    assert first is not None
    first.release()

    matched = workers_runtime_module.lease_configured_primary_worker_manager(
        runtime_paths,
        required_backend_locator=manager.cleanup_locator,
    )
    mismatched = workers_runtime_module.lease_configured_primary_worker_manager(
        runtime_paths,
        required_backend_locator="historical-identity",
    )

    assert matched is not None
    assert matched.manager is manager
    assert mismatched is None
    matched.release()
    # The mismatched lookup holds no lease, so final shutdown reaches the manager at once.
    workers_runtime_module.shutdown_primary_worker_manager(timeout_seconds=0.0)
    manager.shutdown.assert_called_once_with()


@pytest.mark.usefixtures("_fresh_primary_worker_manager")
def test_final_worker_manager_shutdown_reports_a_manager_shutdown_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A manager that fails to shut down fails the final shutdown with its message."""
    manager = MagicMock()
    manager.shutdown.side_effect = WorkerBackendError("containers still running")
    _configure_once(monkeypatch, MagicMock(return_value=manager))
    lease = workers_runtime_module.lease_configured_primary_worker_manager(_runtime_paths(tmp_path))
    assert lease is not None
    lease.release()

    with pytest.raises(
        WorkerBackendError,
        match="Failed to shut down primary worker managers: containers still running",
    ):
        workers_runtime_module.shutdown_primary_worker_manager(timeout_seconds=0.0)


def test_kubernetes_cleanup_identity_ignores_launch_config_but_tracks_resource_owner(tmp_path: Path) -> None:
    """Routine config changes retain cleanup access without crossing resource owners."""
    storage_root = tmp_path / "shared-storage"
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=storage_root,
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_KUBERNETES_WORKER_IMAGE": "test-image",
            "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME": "test-pvc",
        },
    )

    def configured(env: dict[str, str], *, storage_root: Path = storage_root) -> ConfiguredWorkerBackend:
        return workers_runtime_module._configure_primary_worker_backend(
            replace(runtime_paths, storage_root=storage_root, process_env={**runtime_paths.process_env, **env}),
            proxy_url=None,
            proxy_token="worker-token",  # noqa: S106
        )

    base = configured({})
    new_image = configured({"MINDROOM_KUBERNETES_WORKER_IMAGE": "other-image"})

    assert new_image.signature != base.signature
    assert new_image.cleanup_signature == base.cleanup_signature
    assert (
        configured({"MINDROOM_KUBERNETES_WORKER_NAMESPACE": "other-namespace"}).cleanup_signature
        != base.cleanup_signature
    )
    assert configured({}, storage_root=tmp_path / "other-storage").cleanup_signature != base.cleanup_signature


def _kubernetes_runtime_paths(tmp_path: Path) -> RuntimePaths:
    """Return a runtime path set whose primary worker backend is Kubernetes."""
    return resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_KUBERNETES_WORKER_IMAGE": "test-image",
            "MINDROOM_KUBERNETES_WORKER_STORAGE_PVC_NAME": "test-pvc",
        },
    )


def _build_kubernetes_backend_with(monkeypatch: pytest.MonkeyPatch, build: MagicMock) -> None:
    """Keep reading the real Kubernetes backend settings, but build each manager through ``build``."""
    configure = configure_kubernetes_worker_backend
    monkeypatch.setattr(
        workers_runtime_module,
        "configure_kubernetes_worker_backend",
        lambda *args, **kwargs: replace(configure(*args, **kwargs), build=build),
    )


def _count_validation_snapshots(monkeypatch: pytest.MonkeyPatch) -> list[Config]:
    """Replace the tool validation snapshot with a stub that records each config it is built for."""
    built_for: list[Config] = []

    def fake_snapshot(_runtime_paths: RuntimePaths, *, runtime_config: Config) -> dict[str, dict[str, object]]:
        built_for.append(runtime_config)
        return {"shell": {"name": "shell", "call": len(built_for)}}

    monkeypatch.setattr(workers_runtime_module, "_serialized_dedicated_worker_validation_snapshot", fake_snapshot)
    return built_for


def test_bind_worker_launch_config_source_refuses_a_second_source() -> None:
    """Only one owner of the applied config may feed worker launches in a process."""
    with (
        workers_runtime_module.bind_worker_launch_config_source(Config),
        pytest.raises(RuntimeError, match="already bound"),
        workers_runtime_module.bind_worker_launch_config_source(Config),
    ):
        pass
    with workers_runtime_module.bind_worker_launch_config_source(Config):
        pass


def test_current_worker_launch_config_is_derived_once_per_applied_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Every operation on one applied config shares its launch, and a new applied config gets its own."""
    runtime_paths = _runtime_paths(tmp_path)
    built_for = _count_validation_snapshots(monkeypatch)
    first = Config(defaults={"worker_grantable_credentials": ["openai"]})
    second = Config(defaults={"worker_grantable_credentials": ["github_private"]})
    applied = [first]

    with workers_runtime_module.bind_worker_launch_config_source(lambda: applied[-1]):
        launch = workers_runtime_module.current_worker_launch_config(runtime_paths)
        assert workers_runtime_module.current_worker_launch_config(runtime_paths) is launch
        applied.append(second)
        next_launch = workers_runtime_module.current_worker_launch_config(runtime_paths)

    assert built_for == [first, second]
    assert launch.config is first
    assert launch.grantable_credentials == frozenset({"openai"})
    assert launch.tool_validation_snapshot == {"shell": {"name": "shell", "call": 1}}
    assert next_launch.config is second
    assert next_launch.grantable_credentials == frozenset({"github_private"})
    assert next_launch != launch


def test_current_worker_launch_config_rebuilds_after_a_plugin_reload_of_the_same_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A plugin reload keeps the same config object, so resetting the worker launch config must drop its launch too."""
    runtime_paths = _runtime_paths(tmp_path)
    built_for = _count_validation_snapshots(monkeypatch)
    config = Config()

    with workers_runtime_module.bind_worker_launch_config_source(lambda: config):
        launch = workers_runtime_module.current_worker_launch_config(runtime_paths)
        workers_runtime_module.reset_worker_launch_config()
        reloaded = workers_runtime_module.current_worker_launch_config(runtime_paths)

    assert built_for == [config, config]
    assert reloaded is not launch
    assert reloaded.config is config
    assert reloaded.tool_validation_snapshot == {"shell": {"name": "shell", "call": 2}}
    assert reloaded.digest != launch.digest


def test_current_worker_launch_config_refuses_without_an_applied_config(tmp_path: Path) -> None:
    """No bound source, or a source with nothing applied yet, means no dedicated worker launch."""
    runtime_paths = _runtime_paths(tmp_path)

    with pytest.raises(WorkerBackendError, match="Dedicated workers need the applied config"):
        workers_runtime_module.current_worker_launch_config(runtime_paths)
    with (
        workers_runtime_module.bind_worker_launch_config_source(lambda: None),
        pytest.raises(WorkerBackendError, match="Dedicated workers need the applied config"),
    ):
        workers_runtime_module.current_worker_launch_config(runtime_paths)


@pytest.mark.usefixtures("_fresh_primary_worker_manager")
def test_configured_kubernetes_worker_manager_lease_needs_no_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Kubernetes maintenance and status lease the manager before any config is applied."""
    runtime_paths = _kubernetes_runtime_paths(tmp_path)
    monkeypatch.setattr(
        "mindroom.workers.runtime.sandbox_proxy_config",
        lambda _paths: MagicMock(proxy_url=None, proxy_token="worker-token"),  # noqa: S106
    )
    build_manager = MagicMock(return_value=MagicMock(backend_name="kubernetes"))
    _build_kubernetes_backend_with(monkeypatch, build_manager)

    lease = workers_runtime_module.lease_configured_primary_worker_manager(runtime_paths)

    assert lease is not None
    with lease as manager:
        assert manager is build_manager.return_value
    build_manager.assert_called_once()


@pytest.mark.usefixtures("_fresh_primary_worker_manager")
def test_primary_worker_manager_identity_ignores_the_applied_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A config reload neither replaces the worker manager nor changes its identity."""
    runtime_paths = _kubernetes_runtime_paths(tmp_path)
    _count_validation_snapshots(monkeypatch)
    monkeypatch.setattr(
        "mindroom.workers.runtime.sandbox_proxy_config",
        lambda _paths: MagicMock(proxy_url=None, proxy_token="worker-token"),  # noqa: S106
    )
    build_manager = MagicMock(side_effect=lambda *_args, **_kwargs: MagicMock(backend_name="kubernetes"))
    _build_kubernetes_backend_with(monkeypatch, build_manager)
    applied = [Config(defaults={"worker_grantable_credentials": ["openai"]})]
    managers: list[object] = []
    identities: list[str | None] = []
    launches: list[object] = []

    with workers_runtime_module.bind_worker_launch_config_source(lambda: applied[-1]):
        for next_config in (Config(agents={"helper": {"display_name": "Helper"}}), None):
            lease = workers_runtime_module.lease_configured_primary_worker_manager(runtime_paths)
            assert lease is not None
            with lease as manager:
                managers.append(manager)
            identities.append(workers_runtime_module.configured_primary_worker_manager_identity(runtime_paths))
            launches.append(workers_runtime_module.current_worker_launch_config(runtime_paths))
            if next_config is not None:
                applied.append(next_config)

    assert build_manager.call_count == 1
    assert managers[0] is managers[1]
    assert identities[0] == identities[1] is not None
    assert launches[0] != launches[1]


@pytest.mark.usefixtures("_fresh_primary_worker_manager")
def test_auxiliary_scratch_leases_do_not_replace_docker(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Both managers stay cached, and shutdown waits for each outstanding lease."""
    paths = replace(
        _runtime_paths(tmp_path),
        process_env={
            "MINDROOM_WORKER_BACKEND": "docker",
            "MINDROOM_SANDBOX_PROXY_TOKEN": "test-docker",
            "MINDROOM_SCRATCH_WORKER_BACKEND": "kubernetes",
            "MINDROOM_SCRATCH_WORKER_AUTH_TOKEN": "test-scratch",
            "MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "https://{worker}.scratch.example.org",
        },
    )
    docker, scratch = MagicMock(), MagicMock()
    _configure_once(monkeypatch, MagicMock(return_value=docker))
    configure_scratch = MagicMock(
        return_value=ConfiguredWorkerBackend(
            signature=("scratch",),
            cleanup_signature=("cluster",),
            build=lambda _: scratch,
        ),
    )
    monkeypatch.setattr(workers_runtime_module, "configure_kubernetes_worker_backend", configure_scratch)

    primary_lease = workers_runtime_module.lease_configured_primary_worker_manager(paths)
    assert primary_lease is not None
    with primary_lease as primary:
        lease = workers_runtime_module.lease_primary_worker_manager(
            paths,
            proxy_url=None,
            proxy_token="test-docker",  # noqa: S106
            auxiliary_scratch=True,
        )
        same_primary = workers_runtime_module.lease_configured_primary_worker_manager(paths)
        assert same_primary is not None
        with same_primary as manager:
            assert manager is primary is docker
        assert lease.manager is scratch
        assert configure_scratch.call_args.kwargs["auth_token"] == "test-scratch"  # noqa: S105
        workers_runtime_module.begin_primary_worker_manager_shutdown()
        workers_runtime_module.shutdown_primary_worker_manager(timeout_seconds=0)
        docker.shutdown.assert_not_called()
        scratch.shutdown.assert_not_called()
        lease.release()
        scratch.shutdown.assert_called_once()
    docker.shutdown.assert_called_once()
