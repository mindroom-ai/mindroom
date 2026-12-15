"""Tests for primary-owned background script lifecycle management."""

from __future__ import annotations

import asyncio
import functools
import os
import stat
import sys
import threading
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mindroom.api import sandbox_runner as sandbox_runner_module
from mindroom.api.sandbox_runner_scripts import router as sandbox_runner_scripts_router
from mindroom.cancellation import request_task_cancel
from mindroom.config.ai_policy import AIPolicyConfig
from mindroom.config.main import Config
from mindroom.config.models import DefaultsConfig
from mindroom.constants import RuntimePaths
from mindroom.message_target import MessageTarget
from mindroom.path_confinement import write_file_within_root
from mindroom.runtime_env_policy import SANDBOX_RUNTIME_ENV_BY_KEY
from mindroom.script_runs import launch_contract
from mindroom.script_runs import manager as manager_module
from mindroom.script_runs import supervised as supervised_module
from mindroom.script_runs.manager import (
    ScriptRunLimits,
    ScriptRunManager,
    ScriptRunManagerError,
    ScriptRunStatus,
    ScriptRuntimeNotReadyError,
)
from mindroom.script_runs.models import TERMINAL_SCRIPT_RUN_STATES, ScriptRunRecord, ScriptRunState, ScriptToolGrant
from mindroom.script_runs.reasons import PROCESS_EXIT_OBSERVED, RUNTIME_SHUTDOWN, SUPERVISOR_UNAVAILABLE
from mindroom.script_runs.recovery import script_recovery_signature
from mindroom.script_runs.store import MAX_RUN_ERROR_BYTES, ScriptRunStore
from mindroom.script_runs.wire import (
    SCRIPT_PROTOCOL_VERSION,
    ScriptWorkerError,
    WorkerScriptCancel,
    WorkerScriptStatus,
)
from mindroom.shell import supervisor as shell_supervisor_module
from mindroom.shell.registry import ProcessStatus, SignalResult
from mindroom.shell.runner import ShellRunResult
from mindroom.shell.supervisor import ShellSupervisorStartupError
from mindroom.tool_system.runtime_context import ToolRuntimeContext
from mindroom.tool_system.sandbox_proxy import runner_config_snapshot
from mindroom.tool_system.worker_routing import agent_workspace_root_path, worker_root_path
from mindroom.workers.backend import WorkerAllocationUncertainError, WorkerBackendError, run_cancellable_worker_probe
from mindroom.workers.backends.local import _LocalWorkerBackend
from mindroom.workers.backends.static_runner import StaticSandboxRunnerBackend
from mindroom.workers.models import (
    ScriptResourceProfile,
    ScriptResourceProfileName,
    ScriptResourceProfiles,
    WorkerHandle,
    WorkerSpec,
)
from mindroom.workers.runtime import _build_worker_launch_config
from tests.authorization_helpers import make_test_tool_runtime_context
from tests.runtime_fixture_helpers import make_conversation_reader_mock, make_relation_lookup
from tests.support.common import SETTLE_TIMEOUT_SECONDS, loop_runs_while_blocked
from tests.support.turn_inputs import bound_worker_launch_config

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterator

    from mindroom.script_runs.supervised import ScriptSnapshot


def _runtime_paths(
    tmp_path: Path,
    *,
    mode: str | None = "all",
    backend: str | None = None,
    isolated_script_gateway: bool = False,
) -> RuntimePaths:
    process_env = {"MINDROOM_SANDBOX_EXECUTION_MODE": mode} if mode is not None else {}
    if backend is not None:
        process_env["MINDROOM_WORKER_BACKEND"] = backend
    if isolated_script_gateway:
        process_env.update(
            {
                "MINDROOM_SCRIPT_GATEWAY_ISOLATED": "true",
                "MINDROOM_SCRIPT_GATEWAY_URL": "http://script-gateway.test/api/script-gateway",
            },
        )
    return RuntimePaths(
        config_path=tmp_path / "config.yaml",
        config_dir=tmp_path,
        env_path=tmp_path / ".env",
        storage_root=tmp_path / "storage",
        control_state_root=tmp_path / "control",
        process_env=process_env,
    )


def _config(
    *,
    private: bool = False,
    private_scope: str = "user_agent",
    worker_scope: str = "user_agent",
    template_dir: str | None = None,
) -> Config:
    watcher: dict[str, object] = {
        "display_name": "Watcher",
        "worker_scope": worker_scope,
        "tools": ["script", "calculator"],
    }
    if private:
        watcher.pop("worker_scope")
        private_cfg: dict[str, object] = {"per": private_scope, "root": "private/watcher"}
        if template_dir is not None:
            private_cfg["template_dir"] = template_dir
        watcher["private"] = private_cfg
    return Config(
        agents={
            "watcher": watcher,
            "analyzer": {
                "display_name": "Analyzer",
                "worker_scope": worker_scope,
                "tools": ["script", "calculator"],
            },
        },
        defaults={"tools": []},
    )


@pytest.fixture(autouse=True)
def _applied_config() -> Iterator[None]:
    """Bind the applied config script workers launch from, as `mindroom run` does."""
    with bound_worker_launch_config(_config()):
        yield


def _context(
    tmp_path: Path,
    *,
    agent_name: str = "watcher",
    requester_id: str = "@alice:example.test",
    mode: str | None = "all",
    private: bool = False,
    private_scope: str = "user_agent",
    worker_scope: str = "user_agent",
    backend: str | None = None,
    isolated_script_gateway: bool = False,
    template_dir: str | None = None,
) -> ToolRuntimeContext:
    runtime_paths = _runtime_paths(
        tmp_path,
        mode=mode,
        backend=backend,
        isolated_script_gateway=isolated_script_gateway,
    )
    config = _config(
        private=private,
        private_scope=private_scope,
        worker_scope=worker_scope,
        template_dir=template_dir,
    )
    return make_test_tool_runtime_context(
        agent_name=agent_name,
        target=MessageTarget.resolve(
            room_id="!room:example.test",
            thread_id="$thread:example.test",
            reply_to_event_id=None,
        ),
        requester_id=requester_id,
        client=SimpleNamespace(),
        config=config,
        runtime_paths=runtime_paths,
        storage_path=runtime_paths.storage_root,
        relations=make_relation_lookup(),
        conversation_reader=make_conversation_reader_mock(),
    )


@dataclass
class _Broker:
    store: ScriptRunStore
    cancelled_runs: list[str] = field(default_factory=list)
    cancelled_states: list[ScriptRunState] = field(default_factory=list)
    failures: list[BaseException] = field(default_factory=list)

    async def cancel_run(self, run_id: str) -> None:
        run = self.store.get_run(run_id)
        assert run.cancel_requested_at is not None or run.state in TERMINAL_SCRIPT_RUN_STATES
        self.cancelled_runs.append(run_id)
        self.cancelled_states.append(run.state)
        if self.failures:
            raise self.failures.pop(0)


@dataclass
class _WorkerBackend:
    store: ScriptRunStore
    runtime_paths: RuntimePaths
    cleanup_locator: str | None = "locator-a"
    backend_name: str = "test"
    handles: dict[str, WorkerHandle] = field(default_factory=dict)
    specs: list[WorkerSpec] = field(default_factory=list)
    saw_starting: bool = False
    get_worker_thread_ids: list[int] = field(default_factory=list)
    retired_worker_keys: list[str] = field(default_factory=list)
    retire_failures: list[BaseException] = field(default_factory=list)

    def ensure_worker(
        self,
        spec: WorkerSpec,
        *,
        now: float | None = None,
        progress_sink: object | None = None,
    ) -> WorkerHandle:
        del now, progress_sink
        active = self.store.list_runs(include_finished=False)
        self.saw_starting = len(active) == 1 and active[0].state is ScriptRunState.STARTING
        self.specs.append(spec)
        root = worker_root_path(self.runtime_paths.storage_root, spec.worker_key)
        (root / "workspace").mkdir(parents=True, exist_ok=True)
        handle = WorkerHandle(
            worker_id=f"worker-{len(self.handles) + 1}",
            worker_key=spec.worker_key,
            endpoint="http://worker.test/api/sandbox-runner/execute",
            auth_token="worker-token",  # noqa: S106
            status="ready",
            backend_name="test",
            last_used_at=1.0,
            created_at=1.0,
            debug_metadata={"state_root": str(root), "api_root": "http://worker.test/api/sandbox-runner"},
        )
        self.handles[spec.worker_key] = handle
        return handle

    def list_workers(self, *, include_idle: bool = True, now: float | None = None) -> list[WorkerHandle]:
        del include_idle, now
        return list(self.handles.values())

    def get_worker(self, worker_key: str, *, now: float | None = None) -> WorkerHandle | None:
        del now
        self.get_worker_thread_ids.append(threading.get_ident())
        return self.handles.get(worker_key)

    def touch_worker(self, worker_key: str, *, now: float | None = None) -> WorkerHandle | None:
        del now
        return self.handles.get(worker_key)

    def cleanup_idle_workers(self, *, now: float | None = None) -> list[WorkerHandle]:
        del now
        return []

    def record_failure(
        self,
        worker_key: str,
        failure_reason: str,
        *,
        now: float | None = None,
        **_kwargs: object,
    ) -> WorkerHandle:
        del failure_reason, now
        return self.handles[worker_key]

    def retire_worker(self, worker_key: str) -> None:
        if self.retire_failures:
            raise self.retire_failures.pop(0)
        self.retired_worker_keys.append(worker_key)
        self.handles.pop(worker_key, None)

    def shutdown(self) -> None:
        return None


def _profiles(standard: dict[str, dict[str, str]] | None = None) -> ScriptResourceProfiles:
    """Return the chart's default profiles, with *standard* replacing that profile's quantities."""
    standard = standard or {"requests": {"cpu": "250m", "memory": "512Mi"}, "limits": {"cpu": "1", "memory": "2Gi"}}
    return ScriptResourceProfiles(
        default_profile="small",
        profiles={
            "small": ScriptResourceProfile(
                requests={"cpu": "100m", "memory": "256Mi"},
                limits={"cpu": "500m", "memory": "1Gi"},
            ),
            "standard": ScriptResourceProfile(**standard),
            "large": ScriptResourceProfile(
                requests={"cpu": "500m", "memory": "2Gi"},
                limits={"cpu": "2", "memory": "8Gi"},
            ),
        },
    )


@dataclass
class _ProfiledWorkerBackend(_WorkerBackend):
    """Stand in for a backend that enforces bounded script resource profiles."""

    resource_profiles: ScriptResourceProfiles = field(default_factory=_profiles)

    def script_resource_profiles(self) -> ScriptResourceProfiles:
        return self.resource_profiles


@dataclass
class _KubernetesWorkerBackend(_WorkerBackend):
    """Stand in for Kubernetes, the only backend whose script workers survive a primary restart."""

    def script_recovery_signature(self) -> str:
        return "stable-worker-authority"

    def script_resource_recovery_authority(self, resource_profile: str | None) -> dict[str, object]:
        return {"profile": resource_profile, "requests": {}, "limits": {}}


@dataclass
class _WorkerClient:
    store: ScriptRunStore
    launch_paths: dict[str, tuple[Path, Path]] = field(default_factory=dict)
    launch_state_scope_worker_keys: list[str | None] = field(default_factory=list)
    launch_config_snapshots: list[dict[str, object] | None] = field(default_factory=list)
    launch_entries: list[str] = field(default_factory=list)
    cancel_observed_revocation: bool = False
    cancel_forces: list[bool] = field(default_factory=list)
    launched_run_ids: list[str] = field(default_factory=list)
    status_run_ids: list[str] = field(default_factory=list)
    cancelled_run_ids: list[str] = field(default_factory=list)
    next_status: WorkerScriptStatus = field(
        default_factory=lambda: WorkerScriptStatus(state="exited", exit_code=-15),
    )
    status_results: list[WorkerScriptStatus] = field(default_factory=list)
    status_failures: list[BaseException] = field(default_factory=list)
    cancel_failures: list[BaseException] = field(default_factory=list)
    launch_failure: BaseException | None = None
    launch_entered: asyncio.Event | None = None
    second_launch_entered: asyncio.Event | None = None
    launch_release: asyncio.Event | None = None

    async def launch(
        self,
        worker: WorkerHandle,
        *,
        run_id: str,
        source_digest: str,
        gateway_url: str,
        max_runtime_seconds: int,
        entry: str = "script",
        state_scope_worker_key: str | None = None,
        private_agent_names: tuple[str, ...] | None = None,
        config_snapshot: dict[str, object] | None = None,
    ) -> None:
        del source_digest, gateway_url, private_agent_names
        assert max_runtime_seconds > 0
        self.launch_entries.append(entry)
        self.launch_state_scope_worker_keys.append(state_scope_worker_key)
        self.launch_config_snapshots.append(config_snapshot)
        starting = self.store.get_run(run_id)
        assert starting.state is ScriptRunState.STARTING
        assert starting.worker_id == worker.worker_id
        self.launched_run_ids.append(run_id)
        if len(self.launched_run_ids) == 2 and self.second_launch_entered is not None:
            self.second_launch_entered.set()
        workspace = Path(worker.debug_metadata["state_root"]) / "workspace"
        source = workspace / ".mindroom" / "script-runs" / run_id / "source.py"
        token = workspace / ".mindroom" / "script-runs" / run_id / "capability"
        assert source.read_text(encoding="utf-8") == "print('ok')\n"
        assert stat.S_IMODE(source.stat().st_mode) == 0o600
        assert stat.S_IMODE(token.stat().st_mode) == 0o600
        assert stat.S_IMODE(source.parent.stat().st_mode) == 0o700
        self.launch_paths[run_id] = (source, token)
        if self.launch_entered is not None:
            self.launch_entered.set()
        if self.launch_release is not None:
            await self.launch_release.wait()
        if self.launch_failure is not None:
            raise self.launch_failure

    async def status(
        self,
        worker: WorkerHandle,
        *,
        run_id: str,
    ) -> WorkerScriptStatus:
        del worker
        self.status_run_ids.append(run_id)
        if self.status_failures:
            raise self.status_failures.pop(0)
        if self.status_results:
            return self.status_results.pop(0)
        return self.next_status

    async def cancel(
        self,
        worker: WorkerHandle,
        *,
        run_id: str,
        force: bool = False,
    ) -> WorkerScriptCancel:
        del worker
        self.cancel_forces.append(force)
        self.cancelled_run_ids.append(run_id)
        self.cancel_observed_revocation = self.store.get_run(run_id).cancel_requested_at is not None
        if self.cancel_failures:
            raise self.cancel_failures.pop(0)
        return WorkerScriptCancel(cancel_requested=True, already_finished=False, unknown_handle=False)


def _manager(
    tmp_path: Path,
    *,
    mode: str | None = "all",
    backend: str | None = None,
    isolated_script_gateway: bool = False,
) -> tuple[ScriptRunManager, _WorkerBackend, _WorkerClient]:
    context = _context(
        tmp_path,
        mode=mode,
        backend=backend,
        isolated_script_gateway=isolated_script_gateway,
    )
    store = ScriptRunStore(context.runtime_paths)
    backend_type = _KubernetesWorkerBackend if backend == "kubernetes" else _WorkerBackend
    worker_backend = backend_type(store=store, runtime_paths=context.runtime_paths)
    client = _WorkerClient(store=store)
    manager = ScriptRunManager(
        store=store,
        broker=_Broker(store),
        worker_client=client,
        worker_backend=worker_backend,
        gateway_url=(
            "http://script-gateway.test/api/script-gateway"
            if isolated_script_gateway
            else "http://primary.test/api/script-gateway"
        ),
        grant_resolver=lambda _context: (ScriptToolGrant("calculator", "calculate"),),
        cancellation_grace_seconds=0,
        cancellation_poll_interval_seconds=0,
    )
    return manager, worker_backend, client


async def _started(*_args: object, **kwargs: object) -> ShellRunResult:
    return ShellRunResult(message="Started background process", handle=str(kwargs["handle"]))


_DEFAULT_LOCAL_CHECK = ProcessStatus(state="exited", exit_code=-9)


def _fake_local_supervisor(
    monkeypatch: pytest.MonkeyPatch,
    *,
    launch: Callable[..., Awaitable[ShellRunResult]] = _started,
    kill: SignalResult | Callable[[bool], SignalResult] = lambda force: SignalResult(
        outcome="signalled",
        message="Force-killed process" if force else "Terminated process",
    ),
    check: ProcessStatus | Callable[[], ProcessStatus] = _DEFAULT_LOCAL_CHECK,
) -> list[tuple[str, bool]]:
    """Route unsafe-local runs through a fake primary shell supervisor and return the signals it receives."""
    signals: list[tuple[str, bool]] = []

    def signal(_socket_path: str, *, namespace: str, handle: str, force: bool) -> SignalResult:
        del namespace
        signals.append((handle, force))
        return kill if isinstance(kill, SignalResult) else kill(force)

    def status(_socket_path: str, *, namespace: str, handle: str) -> ProcessStatus:
        del namespace, handle
        return check if isinstance(check, ProcessStatus) else check()

    monkeypatch.setattr(manager_module, "ensure_shell_supervisor", lambda: "/control/shell.sock")
    monkeypatch.setattr(supervised_module, "spawn_background_via_supervisor", launch)
    monkeypatch.setattr(supervised_module, "kill_command_via_supervisor", signal)
    monkeypatch.setattr(supervised_module, "check_command_via_supervisor", status)
    return signals


def _handle(run_id: str) -> str:
    return f"shell:{run_id.removeprefix('script-')}"


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_name", ["kubernetes", "docker"])
async def test_launch_persists_recovery_contract_only_for_kubernetes(tmp_path: Path, backend_name: str) -> None:
    """Only isolated Kubernetes launches opt into preserving the process on primary restart."""
    manager, _backend, _client = _manager(tmp_path, backend=backend_name, isolated_script_gateway=True)
    context = _context(tmp_path, backend=backend_name, isolated_script_gateway=True)

    run = await manager.run(context, source="print('ok')\n")

    assert run.state is ScriptRunState.RUNNING
    assert (run.recovery_signature is not None) is (backend_name == "kubernetes")
    assert ScriptRunStore(context.runtime_paths).get_run(run.run_id).recovery_signature == run.recovery_signature


@pytest.mark.asyncio
async def test_recovery_contract_binds_the_authority_the_worker_launches_with(tmp_path: Path) -> None:
    """A turn built from an older config cannot persist recovery authority its worker was not launched with."""
    manager, backend, _client = _manager(tmp_path, backend="kubernetes", isolated_script_gateway=True)
    context = _context(tmp_path, backend="kubernetes", isolated_script_gateway=True)
    stale_defaults = DefaultsConfig(tools=[], worker_grantable_credentials=["openai"])
    stale_turn = replace(context, config=context.config.model_copy(update={"defaults": stale_defaults}))
    signature = functools.partial(
        script_recovery_signature,
        backend=backend,
        agent_name="watcher",
        gateway_url="http://script-gateway.test/api/script-gateway",
        resource_profile=None,
    )

    run = await manager.run(stale_turn, source="print('ok')\n")

    assert run.recovery_signature == signature(config=_config())
    assert run.recovery_signature != signature(config=stale_turn.config)


@pytest.mark.asyncio
async def test_a_launch_admitted_after_a_reload_binds_the_reloaded_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A launch admitted after a reload applied records recovery with the new config, derived off the event loop."""
    manager, backend, _client = _manager(tmp_path, backend="kubernetes", isolated_script_gateway=True)
    context = _context(tmp_path, backend="kubernetes", isolated_script_gateway=True)
    reloaded = _config().model_copy(
        update={"defaults": DefaultsConfig(tools=[], worker_grantable_credentials=["openai"])},
    )
    applied = {"config": _config()}
    admit = manager_module.ScriptRunManager._admit_launch

    async def admit_after_a_reload(self: manager_module.ScriptRunManager) -> None:
        applied["config"] = reloaded
        await admit(self)

    derived_on: list[int] = []

    def derive_launch(_paths: object) -> object:
        # Deriving a launch can build the tool validation snapshot, which must not hold up the event loop.
        derived_on.append(threading.get_ident())
        return _build_worker_launch_config(applied["config"], tool_validation_snapshot={})

    monkeypatch.setattr(manager_module.ScriptRunManager, "_admit_launch", admit_after_a_reload)
    monkeypatch.setattr(manager_module, "current_worker_launch_config", derive_launch)

    run = await manager.run(context, source="print('ok')\n")

    assert derived_on
    assert threading.get_ident() not in derived_on

    assert run.recovery_signature == script_recovery_signature(
        backend=backend,
        config=reloaded,
        agent_name="watcher",
        gateway_url="http://script-gateway.test/api/script-gateway",
        resource_profile=None,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_name", ["kubernetes", "docker"])
@pytest.mark.parametrize("policy_on", [False, True], ids=["policy-off", "policy-on"])
async def test_launch_sends_live_config_and_active_policy(tmp_path: Path, backend_name: str, policy_on: bool) -> None:
    """Kubernetes script workers receive their agents; both backends receive active AI policy on launch."""
    manager, _backend, client = _manager(tmp_path, backend=backend_name, isolated_script_gateway=True)
    context = _context(tmp_path, backend=backend_name, isolated_script_gateway=True)
    if policy_on:
        context.config.ai_policy = AIPolicyConfig(default=[])

    run = await manager.run(context, source="print('ok')\n")

    assert run.state is ScriptRunState.RUNNING
    expected = runner_config_snapshot(context.runtime_paths, context.config)
    assert client.launch_config_snapshots == [expected]
    policy = {"ai_policy": {"default": []}} if policy_on else {}
    if backend_name == "docker":
        assert expected == (policy or None)
    else:
        assert expected is not None
        assert set(cast("dict[str, object]", expected["agents"])) == {"watcher", "analyzer"}
        assert {key: value for key, value in expected.items() if key == "ai_policy"} == policy


async def _wait_for_cancel_request(manager: ScriptRunManager, run_id: str) -> None:
    while manager.store.get_run(run_id).cancel_requested_at is None:  # noqa: ASYNC110
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_worker_launch_sees_durable_intent_and_private_snapshot(tmp_path: Path) -> None:
    """Worker allocation sees durable intent, then the launch sees private snapshotted files."""
    manager, backend, client = _manager(tmp_path)
    context = _context(tmp_path)

    run = await manager.run(
        context,
        source="print('ok')\n",
        limits=ScriptRunLimits(max_concurrent_runs=2, max_tool_calls_per_minute=4, max_runtime_hours=1),
    )

    assert backend.saw_starting is True
    assert run.state is ScriptRunState.RUNNING
    assert run.worker_key is not None
    assert run.worker_id == "worker-1"
    assert run.worker_backend_locator == backend.cleanup_locator
    assert backend.specs == [
        WorkerSpec(
            run.worker_key,
            private_agent_names=frozenset(),
            mirror_grantable_credentials=False,
            state_scope_worker_key="v1:default:user_agent:~@alice:example.test:watcher",
        ),
    ]
    assert backend.specs[0].wait_for_setup is False
    assert client.launched_run_ids == [run.run_id]
    assert run.max_tool_calls_per_minute == 4
    assert run.max_runtime_seconds == 3600
    assert run.snapshot_locator is not None
    assert (context.runtime_paths.storage_root / run.snapshot_locator / "source.py").is_file()
    assert client.launch_paths[run.run_id][0].is_file()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("requested_profile", "selected_profile", "expected_requests", "expected_limits"),
    [
        (None, "small", {"cpu": "100m", "memory": "256Mi"}, {"cpu": "500m", "memory": "1Gi"}),
        ("standard", "standard", {"cpu": "250m", "memory": "512Mi"}, {"cpu": "1", "memory": "2Gi"}),
    ],
)
async def test_launch_snapshots_selected_resource_profile_before_worker_creation(
    tmp_path: Path,
    requested_profile: ScriptResourceProfileName | None,
    selected_profile: ScriptResourceProfileName,
    expected_requests: dict[str, str],
    expected_limits: dict[str, str],
) -> None:
    """An explicit or default profile resolves to administrator-owned quantities before durable launch."""
    manager, _backend, _client = _manager(tmp_path)
    backend = _ProfiledWorkerBackend(store=manager.store, runtime_paths=_backend.runtime_paths)
    manager.worker_backend = backend

    run = await manager.run(
        _context(tmp_path),
        source="print('ok')\n",
        resource_profile=requested_profile,
    )

    assert backend.specs[-1].resource_profile == selected_profile
    assert run.resource_profile == selected_profile
    assert run.resource_requests == expected_requests
    assert run.resource_limits == expected_limits
    assert manager.store.get_run(run.run_id) == run


def test_resource_profiles_report_the_backend_quantities_or_none(tmp_path: Path) -> None:
    """The model sees each profile's exact quantities, or no profiles from a backend that enforces none."""
    manager, backend, _client = _manager(tmp_path)

    assert manager.resource_profiles() == {"default_profile": None, "profiles": {}}

    manager.worker_backend = _ProfiledWorkerBackend(store=manager.store, runtime_paths=backend.runtime_paths)

    assert manager.resource_profiles() == {
        "default_profile": "small",
        "profiles": {
            "small": {"requests": {"cpu": "100m", "memory": "256Mi"}, "limits": {"cpu": "500m", "memory": "1Gi"}},
            "standard": {"requests": {"cpu": "250m", "memory": "512Mi"}, "limits": {"cpu": "1", "memory": "2Gi"}},
            "large": {"requests": {"cpu": "500m", "memory": "2Gi"}, "limits": {"cpu": "2", "memory": "8Gi"}},
        },
    }


@pytest.mark.asyncio
async def test_launch_rejects_explicit_profile_without_backend_support(tmp_path: Path) -> None:
    """An agent cannot turn a profile name into unenforced local or backend-specific resources."""
    manager, backend, _client = _manager(tmp_path)

    with pytest.raises(
        ScriptRunManagerError,
        match="Resource profiles require a worker backend that advertises enforceable profiles",
    ):
        await manager.run(
            _context(tmp_path),
            source="print('ok')\n",
            resource_profile="large",
        )

    assert backend.specs == []
    assert manager.store.list_runs() == []


@pytest.mark.asyncio
async def test_launch_snapshots_profile_from_the_backend_admitted_after_launch_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A config refresh during admission cannot make persisted quantities differ from the worker backend."""
    manager, unprofiled_backend, client = _manager(tmp_path)
    manager.worker_backend = _ProfiledWorkerBackend(store=manager.store, runtime_paths=unprofiled_backend.runtime_paths)
    admitted_backend = _ProfiledWorkerBackend(
        store=manager.store,
        runtime_paths=unprofiled_backend.runtime_paths,
        cleanup_locator="locator-b",
        resource_profiles=_profiles(
            standard={"requests": {"cpu": "400m", "memory": "1Gi"}, "limits": {"cpu": "1", "memory": "3Gi"}},
        ),
    )
    original_admit = ScriptRunManager._admit_launch

    async def admit_and_refresh(self: ScriptRunManager) -> None:
        await original_admit(self)
        self.worker_backend = admitted_backend

    monkeypatch.setattr(ScriptRunManager, "_admit_launch", admit_and_refresh)

    run = await manager.run(
        _context(tmp_path),
        source="print('ok')\n",
        resource_profile="standard",
    )

    assert run.worker_backend_locator == "locator-b"
    assert run.resource_requests == {"cpu": "400m", "memory": "1Gi"}
    assert run.resource_limits == {"cpu": "1", "memory": "3Gi"}
    assert admitted_backend.specs[-1].resource_profile == "standard"
    assert client.launched_run_ids


@pytest.mark.asyncio
async def test_launch_persists_backend_admitted_after_global_launch_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend swap before gate admission cannot leave the run pinned to the stale owner."""
    manager, stale_backend, _client = _manager(tmp_path)
    replacement_backend = _WorkerBackend(
        store=manager.store,
        runtime_paths=stale_backend.runtime_paths,
        cleanup_locator="locator-b",
    )
    gate_entered = asyncio.Event()
    release_gate = asyncio.Event()
    admit_launch = ScriptRunManager._admit_launch

    async def block_before_admission(self: ScriptRunManager) -> None:
        gate_entered.set()
        await release_gate.wait()
        await admit_launch(self)

    monkeypatch.setattr(ScriptRunManager, "_admit_launch", block_before_admission)
    launch = asyncio.create_task(manager.run(_context(tmp_path), source="print('ok')\n"))
    await gate_entered.wait()
    manager.worker_backend = replacement_backend
    release_gate.set()

    run = await launch

    assert run.worker_backend_locator == replacement_backend.cleanup_locator
    assert stale_backend.specs == []
    assert len(replacement_backend.specs) == 1


@pytest.mark.asyncio
async def test_local_launch_keeps_workspace_code_out_of_the_shim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shim runs from the workspace, so neither its cwd nor its `HOME` may reach `sys.path`."""
    manager, _backend, _client = _manager(tmp_path, mode="local")
    launched_argv: list[list[str]] = []

    async def launch_local(*args: object, **kwargs: object) -> ShellRunResult:
        launched_argv.append(list(cast("list[str]", kwargs["argv"])))
        return await _started(*args, **kwargs)

    _fake_local_supervisor(monkeypatch, launch=launch_local)

    await manager.run(_context(tmp_path, mode="local"), source="print('ok')\n")

    assert [argv[:5] for argv in launched_argv] == [[sys.executable, "-P", "-s", "-m", "mindroom.script_runs.shim"]]


@pytest.mark.asyncio
async def test_local_launch_puts_mindroom_agent_first_on_the_script_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unsafe-local script finds `mindroom-agent` without inheriting the service virtualenv."""
    service_venv = tmp_path / "service-venv"
    service_bin = service_venv / "bin"
    service_bin.mkdir(parents=True)
    monkeypatch.setattr(sys, "prefix", str(service_venv))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "base-python"))
    monkeypatch.setattr(sys, "executable", str(service_bin / "python"))
    monkeypatch.setenv("VIRTUAL_ENV", str(service_venv))
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", str(service_venv))
    monkeypatch.setenv("UV_ACTIVE", "1")
    monkeypatch.setenv("PATH", os.pathsep.join((str(service_bin), os.defpath)))
    manager, _backend, _client = _manager(tmp_path, mode="local")
    launched_envs: list[dict[str, str]] = []

    async def launch_local(*args: object, **kwargs: object) -> ShellRunResult:
        launched_envs.append(cast("dict[str, str]", kwargs["env"]))
        return await _started(*args, **kwargs)

    _fake_local_supervisor(monkeypatch, launch=launch_local)
    context = _context(tmp_path, mode="local")

    await manager.run(context, source="print('ok')\n")

    (env,) = launched_envs
    assert {name: env[name] for name in ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "UV_ACTIVE") if name in env} == {}
    launcher_bin = context.runtime_paths.storage_root / "agent_cli_bin"
    assert env["PATH"] == os.pathsep.join((str(launcher_bin), os.defpath))
    assert os.access(launcher_bin / "mindroom-agent", os.X_OK)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["all", "local"])
async def test_shutdown_fence_drains_admitted_launch_and_rejects_racing_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    """Shutdown admission covers both worker and explicitly unsafe local launches."""
    manager, _backend, client = _manager(tmp_path, mode=mode)
    launch_entered = asyncio.Event()
    release_launch = asyncio.Event()
    if mode == "all":
        client.launch_entered = launch_entered
        client.launch_release = release_launch
    else:

        async def launch_local(*args: object, **kwargs: object) -> ShellRunResult:
            launch_entered.set()
            await release_launch.wait()
            return await _started(*args, **kwargs)

        _fake_local_supervisor(monkeypatch, launch=launch_local)

    admitted_launch = asyncio.create_task(manager.run(_context(tmp_path, mode=mode), source="print('ok')\n"))
    await asyncio.wait_for(launch_entered.wait(), timeout=SETTLE_TIMEOUT_SECONDS)
    fence = asyncio.create_task(manager.begin_shutdown())
    await asyncio.sleep(0)

    with pytest.raises(ScriptRunManagerError, match="runtime is shutting down"):
        await manager.run(_context(tmp_path, mode=mode), source="print('blocked')\n")

    assert len(manager.store.list_runs()) == 1
    assert fence.done() is False
    release_launch.set()
    await admitted_launch
    await fence

    with pytest.raises(ScriptRunManagerError, match="runtime is shutting down"):
        await manager.run(_context(tmp_path, mode=mode), source="print('still blocked')\n")
    assert len(manager.store.list_runs()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("already_cancelled", [False, True], ids=["active-launch", "already-cancelled-launch"])
async def test_shutdown_interrupts_script_check_worker_readiness_and_retires_by_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    already_cancelled: bool,
) -> None:
    """An allocated worker that never becomes ready must not hold script launch admission."""
    manager, backend, client = _manager(tmp_path, mode=None, backend="docker")
    context = _context(tmp_path, mode=None, backend="docker")
    waiting, release, probe_finished = threading.Event(), threading.Event(), threading.Event()
    ensure_worker = backend.ensure_worker

    def blocked_probe() -> None:
        waiting.set()
        release.wait()
        probe_finished.set()

    def await_readiness(spec: WorkerSpec) -> WorkerHandle:
        worker = ensure_worker(spec)
        run_cancellable_worker_probe(blocked_probe)
        return worker

    monkeypatch.setattr(backend, "ensure_worker", await_readiness)
    launch = asyncio.create_task(manager.run(context, source="print('ok')\n", script_check_rule_uid="test-check"))
    try:
        assert await asyncio.to_thread(waiting.wait, SETTLE_TIMEOUT_SECONDS)
        if already_cancelled:
            launch.cancel()
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(launch), timeout=0.2)
        else:
            request_task_cancel(launch, process_shutdown=True)
        await asyncio.wait_for(manager.begin_shutdown(), timeout=2.0)
        with pytest.raises(asyncio.CancelledError):
            await launch
        assert not probe_finished.is_set()

        [pending] = manager.store.list_runs(include_finished=False)
        assert pending.cancellation_reason == RUNTIME_SHUTDOWN
        assert pending.cancel_requested_at is not None
        assert pending.worker_id is None
        assert list(backend.handles) == [pending.worker_key]
        assert client.launched_run_ids == []

        finished = await manager.reconcile_durable(run_id=pending.run_id)
        assert finished.state is ScriptRunState.INTERRUPTED
        assert backend.retired_worker_keys == [pending.worker_key]
        assert backend.handles == {}
    finally:
        release.set()
        await asyncio.gather(launch, return_exceptions=True)
        assert await asyncio.to_thread(probe_finished.wait, SETTLE_TIMEOUT_SECONDS)


@pytest.mark.asyncio
async def test_script_shutdown_releases_an_outstanding_plain_worker_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plain script launch can yield its durable key before its cache-only Docker work returns."""
    manager, backend, _ = _manager(tmp_path, mode=None, backend="docker")
    entered, release, done = threading.Event(), threading.Event(), threading.Event()

    def cache_only() -> None:
        entered.set()
        release.wait()
        done.set()

    def ensure(_spec: WorkerSpec) -> WorkerHandle:
        run_cancellable_worker_probe(cache_only)
        raise AssertionError

    monkeypatch.setattr(backend, "ensure_worker", ensure)
    launch = asyncio.create_task(manager.run(_context(tmp_path, mode=None, backend="docker"), source="print('ok')\n"))
    try:
        assert await asyncio.to_thread(entered.wait, 5.0)
        await asyncio.wait_for(manager.begin_shutdown(), timeout=2.0)
        assert isinstance((await asyncio.gather(launch, return_exceptions=True))[0], ScriptRunManagerError)
        [pending] = manager.store.list_runs(include_finished=False)
        assert pending.cancellation_reason == RUNTIME_SHUTDOWN
        assert pending.worker_key is not None
        assert not done.is_set()
    finally:
        release.set()
        await asyncio.gather(launch, return_exceptions=True)
    assert await asyncio.to_thread(done.wait, 5.0)


@pytest.mark.asyncio
async def test_script_allocation_timeout_defers_retirement_to_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Do not discard an ambiguous Docker allocation's durable owner on launch failure."""
    manager, backend, _ = _manager(tmp_path, mode=None, backend="docker")
    ensure_worker = backend.ensure_worker

    def lost_response(spec: WorkerSpec) -> WorkerHandle:
        ensure_worker(spec)
        raise WorkerAllocationUncertainError

    monkeypatch.setattr(backend, "ensure_worker", lost_response)
    with pytest.raises(ScriptRunManagerError):
        await manager.run(_context(tmp_path, mode=None, backend="docker"), source="print('ok')\n")

    [pending] = manager.store.list_runs(include_finished=False)
    assert pending.cancel_requested_at is not None
    assert list(backend.handles) == [pending.worker_key]
    assert not backend.retired_worker_keys
    await manager.reconcile_durable(run_id=pending.run_id)
    assert backend.retired_worker_keys == [pending.worker_key]


@pytest.mark.asyncio
async def test_worker_launch_without_a_backend_is_rejected_before_creating_durable_intent(tmp_path: Path) -> None:
    """A safe unavailable backend must not create a script row that can never launch."""
    manager, _backend, _client = _manager(tmp_path)
    manager.worker_backend = None
    grant_resolver = Mock(return_value=())
    manager.grant_resolver = grant_resolver

    with pytest.raises(ScriptRunManagerError, match="worker backend is unavailable"):
        await manager.run(_context(tmp_path), source="print('unavailable')\n")

    grant_resolver.assert_not_called()
    assert manager.store.list_runs() == []


@pytest.mark.asyncio
async def test_worker_workflow_launch_checks_startup_fence_before_backend(tmp_path: Path) -> None:
    """A worker-backed workflow can retry while startup has yet to publish the backend."""
    manager, backend, client = _manager(tmp_path, mode=None, backend="docker")
    context = _context(tmp_path, mode=None, backend="docker")
    launch = functools.partial(manager.run, context, source="print('ok')\n", workflow_run_id="workflow-first")
    manager.worker_backend = None
    await manager.begin_startup_reconciliation()
    try:
        with pytest.raises(ScriptRuntimeNotReadyError, match="reconciliation is in progress"):
            await launch()
    finally:
        await manager.end_startup_reconciliation()

    with pytest.raises(ScriptRunManagerError, match="worker backend is unavailable"):
        await launch()
    assert manager.store.list_runs() == []
    assert client.launched_run_ids == []

    manager.worker_backend = backend
    run = await launch()
    assert run.state is ScriptRunState.RUNNING
    assert client.launched_run_ids == [run.run_id]


@pytest.mark.asyncio
async def test_static_worker_backend_rejects_script_before_creating_any_state(tmp_path: Path) -> None:
    """A shared static proxy cannot host an isolated one-shot background script."""
    manager, _backend, client = _manager(tmp_path)
    static_backend = StaticSandboxRunnerBackend(
        api_root="http://runner",
        auth_token="token",  # noqa: S106
    )
    manager.worker_backend = static_backend
    grant_resolver = Mock(return_value=())
    manager.grant_resolver = grant_resolver

    with pytest.raises(ScriptRunManagerError, match="dedicated Docker or isolated Kubernetes worker backend"):
        await manager.run(_context(tmp_path, backend="static"), source="print('unavailable')\n")

    grant_resolver.assert_not_called()
    assert manager.store.list_runs() == []
    assert static_backend.list_workers() == []
    assert client.launched_run_ids == []


def test_script_backend_must_actually_support_exact_retirement(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A cleanup locator is not enough without a real method that can retire a worker."""
    backend = _LocalWorkerBackend(
        worker_root=tmp_path / "workers",
        api_root="/api/sandbox-runner",
        idle_timeout_seconds=10.0,
    )
    monkeypatch.setattr(backend, "cleanup_locator", "cleanup-locator")

    with pytest.raises(ScriptRunManagerError, match="does not support exact worker retirement"):
        manager_module._require_script_worker_backend(backend)


@pytest.mark.asyncio
async def test_kubernetes_worker_rejects_scripts_without_a_gateway_only_listener(tmp_path: Path) -> None:
    """A pod must not receive network access to the primary API's non-gateway routes."""
    manager, backend, client = _manager(tmp_path)
    grant_resolver = Mock(return_value=())
    manager.grant_resolver = grant_resolver

    with pytest.raises(ScriptRunManagerError, match="gateway-only listener"):
        await manager.run(_context(tmp_path, backend="kubernetes"), source="print('unavailable')\n")

    grant_resolver.assert_not_called()
    assert manager.store.list_runs() == []
    assert backend.specs == []
    assert client.launched_run_ids == []


@pytest.mark.asyncio
async def test_kubernetes_worker_accepts_scripts_with_an_explicit_isolated_gateway(tmp_path: Path) -> None:
    """An operator-attested path-only listener admits a run without weakening the default."""
    manager, backend, client = _manager(
        tmp_path,
        backend="kubernetes",
        isolated_script_gateway=True,
    )

    run = await manager.run(
        _context(
            tmp_path,
            backend="kubernetes",
            isolated_script_gateway=True,
        ),
        source="print('ok')\n",
    )

    assert run.state is ScriptRunState.RUNNING
    assert backend.specs == [
        WorkerSpec(
            run.worker_key or "",
            private_agent_names=frozenset(),
            mirror_grantable_credentials=False,
            state_scope_worker_key="v1:default:user_agent:~@alice:example.test:watcher",
        ),
    ]
    assert len(client.launched_run_ids) == 1


@pytest.mark.asyncio
async def test_kubernetes_worker_requires_an_explicit_gateway_with_isolation_attestation(tmp_path: Path) -> None:
    """The isolation flag alone must not reinterpret a general API URL as a gateway-only listener."""
    manager, backend, client = _manager(
        tmp_path,
        backend="kubernetes",
        isolated_script_gateway=True,
    )
    grant_resolver = Mock(return_value=())
    manager.grant_resolver = grant_resolver
    context = _context(
        tmp_path,
        backend="kubernetes",
        isolated_script_gateway=True,
    )
    context = replace(
        context,
        runtime_paths=replace(
            context.runtime_paths,
            process_env={
                "MINDROOM_SANDBOX_EXECUTION_MODE": "all",
                "MINDROOM_WORKER_BACKEND": "kubernetes",
                "MINDROOM_SCRIPT_GATEWAY_ISOLATED": "true",
            },
        ),
    )

    with pytest.raises(ScriptRunManagerError, match="gateway-only listener"):
        await manager.run(context, source="print('ok')\n")

    grant_resolver.assert_not_called()
    assert manager.store.list_runs() == []
    assert backend.specs == []
    assert client.launched_run_ids == []


@pytest.mark.asyncio
async def test_worker_launch_requires_primary_visible_state_before_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A remote handle without shared-state proof cannot receive primary-only paths."""
    manager, backend, _client = _manager(tmp_path)
    snapshot_writes: list[str] = []

    def ensure_worker_without_visible_state(
        spec: WorkerSpec,
        *,
        now: float | None = None,
        progress_sink: object | None = None,
    ) -> WorkerHandle:
        del now, progress_sink
        return WorkerHandle(
            worker_id="static-worker",
            worker_key=spec.worker_key,
            endpoint="http://worker.test/api/sandbox-runner/execute",
            auth_token="worker-token",  # noqa: S106
            status="ready",
            backend_name="static_runner",
            last_used_at=1.0,
            created_at=1.0,
            debug_metadata={"api_root": "http://worker.test/api/sandbox-runner"},
        )

    def record_snapshot_write(
        _workspace: Path,
        run_id: str,
        *,
        source: bytes,
        token: str,
        fresh_attempt: bool,
    ) -> ScriptSnapshot:
        del source, token, fresh_attempt
        snapshot_writes.append(run_id)
        message = "snapshot creation must not be reached"
        raise AssertionError(message)

    monkeypatch.setattr(backend, "ensure_worker", ensure_worker_without_visible_state)
    monkeypatch.setattr(manager_module, "_write_snapshot", record_snapshot_write)

    with pytest.raises(ScriptRunManagerError, match="visible state root or subpath"):
        await manager.run(_context(tmp_path), source="print('ok')\n")

    assert snapshot_writes == []
    [failed] = manager.store.list_runs()
    assert failed.state is ScriptRunState.FAILED


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "text"),
    [
        (RuntimeError("worker pool exhausted"), "worker pool exhausted"),
        (TimeoutError(), "TimeoutError"),
        (RuntimeError("x" * (MAX_RUN_ERROR_BYTES + 1)), "x" * MAX_RUN_ERROR_BYTES),
    ],
    ids=["with_text", "without_text", "oversized"],
)
async def test_a_launch_that_raises_fails_its_run_with_why(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    text: str,
) -> None:
    """A run whose launch raises fails with the exception's bounded text, or its type name when it has none."""
    manager, backend, _client = _manager(tmp_path)

    def fail(*_arguments: object, **_options: object) -> WorkerHandle:
        raise error

    monkeypatch.setattr(backend, "ensure_worker", fail)

    with pytest.raises(type(error)):
        await manager.run(_context(tmp_path), source="print('ok')\n")

    [failed] = manager.store.list_runs()
    assert (failed.state, failed.error, failed.cancellation_reason) == (ScriptRunState.FAILED, text, text)


@pytest.mark.asyncio
async def test_launch_grants_are_restricted_by_configured_allowed_tools(tmp_path: Path) -> None:
    """The authored allowlist can only narrow the agent's resolved launch surface."""
    manager, _backend, _client = _manager(tmp_path)
    manager.grant_resolver = lambda _context: (
        ScriptToolGrant("calculator", "calculate"),
        ScriptToolGrant("website", "read_url"),
    )
    manager.toolkit_name_resolver = lambda _context: frozenset({"calculator", "website"})

    run = await manager.run(
        _context(tmp_path),
        source="print('ok')\n",
        limits=ScriptRunLimits(allowed_tools=("calculator",)),
    )

    assert run.grants == (ScriptToolGrant("calculator", "calculate"),)
    assert run.preapprove_launch_grants is True


@pytest.mark.asyncio
async def test_launch_allows_an_eligible_toolkit_with_no_current_functions(tmp_path: Path) -> None:
    """A degraded optional integration must not make the entire allowlist invalid."""
    manager, _backend, _client = _manager(tmp_path)
    manager.grant_resolver = lambda _context: (ScriptToolGrant("calculator", "calculate"),)
    manager.toolkit_name_resolver = lambda _context: frozenset({"calculator", "temporarily-empty"})

    run = await manager.run(
        _context(tmp_path),
        source="print('ok')\n",
        limits=ScriptRunLimits(allowed_tools=("calculator", "temporarily-empty")),
    )

    assert run.grants == (ScriptToolGrant("calculator", "calculate"),)
    assert run.preapprove_launch_grants is True


@pytest.mark.asyncio
async def test_launch_rejects_an_allowlist_naming_filesystem_by_an_old_name(tmp_path: Path) -> None:
    """A saved file or coding entry neither grants filesystem nor narrows the allowlist: the launch says what to write."""
    manager, _backend, _client = _manager(tmp_path)
    manager.toolkit_name_resolver = lambda _context: frozenset({"calculator", "filesystem"})

    for old_name in ("file", "coding"):
        with pytest.raises(ScriptRunManagerError, match=rf"toolkit names: {old_name}\. .*name filesystem"):
            await manager.run(
                _context(tmp_path),
                source="print('ok')\n",
                limits=ScriptRunLimits(allowed_tools=(old_name,)),
            )

    manager.toolkit_name_resolver = lambda _context: frozenset({"calculator", "triggers"})
    with pytest.raises(
        ScriptRunManagerError,
        match=r"toolkit names: external_trigger_manager\. .*name triggers instead of external_trigger_manager",
    ):
        await manager.run(
            _context(tmp_path),
            source="print('ok')\n",
            limits=ScriptRunLimits(allowed_tools=("external_trigger_manager",)),
        )


@pytest.mark.asyncio
async def test_launch_rejects_unknown_allowed_toolkit_before_durable_work(tmp_path: Path) -> None:
    """A typo in the authored SDK allowlist must fail clearly instead of granting an empty surface."""
    manager, backend, _client = _manager(tmp_path)

    with pytest.raises(ScriptRunManagerError, match=r"unknown or ineligible toolkit.*typo-tool"):
        await manager.run(
            _context(tmp_path),
            source="print('ok')\n",
            limits=ScriptRunLimits(allowed_tools=("calculator", "typo-tool")),
        )

    assert manager.store.list_runs() == []
    assert backend.specs == []


@pytest.mark.asyncio
async def test_launch_admission_remains_fenced_until_every_reconciliation_owner_finishes(tmp_path: Path) -> None:
    """One cleanup pass cannot reopen launches while another reconciliation still owns the fence."""
    manager, _backend, _client = _manager(tmp_path)
    context = _context(tmp_path)
    await manager.begin_startup_reconciliation()
    await manager.begin_startup_reconciliation()

    await manager.end_startup_reconciliation()
    with pytest.raises(ScriptRunManagerError, match="reconciliation is in progress"):
        await manager.run(context, source="print('blocked')\n")

    await manager.end_startup_reconciliation()
    launched = await manager.run(context, source="print('ok')\n")
    assert launched.state is ScriptRunState.RUNNING


@pytest.mark.asyncio
async def test_cancelled_reconciliation_drain_reopens_launch_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation after acquiring a fence releases it without cancelling an admitted launch."""
    manager, _backend, _client = _manager(tmp_path)
    await manager._admit_launch()
    drain_started = asyncio.Event()
    wait_for_drain = manager._launches_drained.wait

    async def observe_drain() -> bool:
        drain_started.set()
        return await wait_for_drain()

    monkeypatch.setattr(manager._launches_drained, "wait", observe_drain)
    reconciliation = asyncio.create_task(manager.begin_startup_reconciliation())
    await drain_started.wait()
    reconciliation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reconciliation
    await manager._release_launch_admission()

    launched = await manager.run(_context(tmp_path), source="print('ok')\n")
    assert launched.state is ScriptRunState.RUNNING


@pytest.mark.asyncio
async def test_cancelled_reconciliation_contender_preserves_existing_fence(tmp_path: Path) -> None:
    """A caller cancelled before acquiring ownership cannot release another caller's fence."""
    manager, _backend, _client = _manager(tmp_path)
    await manager.begin_startup_reconciliation()
    contender_started = asyncio.Event()

    async def begin_contender() -> None:
        contender_started.set()
        await manager.begin_startup_reconciliation()

    async with manager._launch_admission_lock:
        contender = asyncio.create_task(begin_contender())
        await contender_started.wait()
        contender.cancel()
        with pytest.raises(asyncio.CancelledError):
            await contender

    with pytest.raises(ScriptRunManagerError, match="reconciliation is in progress"):
        await manager.run(_context(tmp_path), source="print('blocked')\n")
    await manager.end_startup_reconciliation()
    launched = await manager.run(_context(tmp_path), source="print('ok')\n")
    assert launched.state is ScriptRunState.RUNNING


@pytest.mark.asyncio
async def test_worker_keys_are_requester_and_agent_scoped(tmp_path: Path) -> None:
    """Different owners cannot share a user-agent worker or its run directory."""
    manager, _backend, _client = _manager(tmp_path)

    alice = await manager.run(_context(tmp_path), source="print('ok')\n")
    bob = await manager.run(_context(tmp_path, requester_id="@bob:example.test"), source="print('ok')\n")

    assert alice.worker_key != bob.worker_key
    assert alice.worker_id != bob.worker_id


@pytest.mark.asyncio
async def test_concurrent_scripts_use_run_pinned_worker_roots_and_routes(tmp_path: Path) -> None:
    """A narrow run's worker cannot select or locate a sibling run's snapshot."""
    manager, backend, _client = _manager(tmp_path)
    manager.grant_resolver = lambda _context: (
        ScriptToolGrant("calculator", "calculate"),
        ScriptToolGrant("website", "read_url"),
    )
    manager.toolkit_name_resolver = lambda _context: frozenset({"calculator", "website"})
    context = _context(tmp_path)

    broad = await manager.run(
        context,
        source="print('ok')\n",
        limits=ScriptRunLimits(allowed_tools=("calculator", "website")),
    )
    narrow = await manager.run(
        context,
        source="print('ok')\n",
        limits=ScriptRunLimits(allowed_tools=("calculator",)),
    )

    assert broad.worker_key is not None
    assert narrow.worker_key is not None
    assert broad.worker_key != narrow.worker_key
    assert broad.worker_key.endswith(":watcher")
    assert narrow.worker_key.endswith(":watcher")
    assert broad.worker_id != narrow.worker_id
    broad_root = Path(backend.handles[broad.worker_key].debug_metadata["state_root"])
    narrow_root = Path(backend.handles[narrow.worker_key].debug_metadata["state_root"])
    assert broad_root != narrow_root
    assert not (narrow_root / "workspace" / ".mindroom" / "script-runs" / broad.run_id).exists()
    assert {path.parent.name for path in narrow_root.rglob("capability")} == {narrow.run_id}

    (narrow_root / "venv" / "bin").mkdir(parents=True)
    (narrow_root / "venv" / "bin" / "python").symlink_to(Path(sys.executable))
    dedicated_paths = RuntimePaths(
        config_path=context.runtime_paths.config_path,
        config_dir=context.runtime_paths.config_dir,
        env_path=context.runtime_paths.env_path,
        storage_root=narrow_root,
        process_env={
            SANDBOX_RUNTIME_ENV_BY_KEY["dedicated_worker_key"]: narrow.worker_key,
            SANDBOX_RUNTIME_ENV_BY_KEY["dedicated_worker_root"]: str(narrow_root),
        },
    )
    app = FastAPI()
    app.include_router(sandbox_runner_scripts_router)
    sandbox_runner_module.initialize_sandbox_runner_app(
        app,
        dedicated_paths,
        config=context.config,
        runner_token="worker-token",  # noqa: S106
    )
    route_client = TestClient(app)
    headers = {"x-mindroom-sandbox-token": "worker-token"}

    sibling_key = route_client.post(
        "/api/sandbox-runner/scripts/run",
        headers=headers,
        json={
            "run_id": broad.run_id,
            "worker_key": broad.worker_key,
            "source_digest": broad.source_digest,
            "max_runtime_seconds": broad.max_runtime_seconds,
            "protocol_version": SCRIPT_PROTOCOL_VERSION,
            "gateway_url": "http://primary.test/api/script-gateway",
            "private_agent_names": [],
        },
    )
    sibling_snapshot = route_client.post(
        "/api/sandbox-runner/scripts/run",
        headers=headers,
        json={
            "run_id": broad.run_id,
            "worker_key": narrow.worker_key,
            "source_digest": broad.source_digest,
            "max_runtime_seconds": broad.max_runtime_seconds,
            "protocol_version": SCRIPT_PROTOCOL_VERSION,
            "gateway_url": "http://primary.test/api/script-gateway",
            "private_agent_names": [],
        },
    )

    assert sibling_key.status_code == 400
    assert "dedicated worker" in sibling_key.json()["detail"].lower()
    assert sibling_snapshot.status_code == 400
    assert "unavailable" in sibling_snapshot.json()["detail"].lower()


@pytest.mark.parametrize("configured_scope", ["shared", "user"])
@pytest.mark.asyncio
async def test_script_process_scope_is_user_agent_independent_of_tool_scope(
    tmp_path: Path,
    configured_scope: str,
) -> None:
    """Script processes never reuse a worker across requesters or agents."""
    manager, _backend, _client = _manager(tmp_path)

    alice_watcher = await manager.run(
        _context(tmp_path, worker_scope=configured_scope),
        source="print('ok')\n",
    )
    bob_watcher = await manager.run(
        _context(tmp_path, requester_id="@bob:example.test", worker_scope=configured_scope),
        source="print('ok')\n",
    )
    alice_analyzer = await manager.run(
        _context(tmp_path, agent_name="analyzer", worker_scope=configured_scope),
        source="print('ok')\n",
    )

    assert alice_watcher.worker_key is not None
    assert ":user_agent:" in alice_watcher.worker_key
    assert len({alice_watcher.worker_key, bob_watcher.worker_key, alice_analyzer.worker_key}) == 3


@pytest.mark.asyncio
async def test_script_process_target_preserves_private_agent_visibility(tmp_path: Path) -> None:
    """A private script keeps a run-specific worker but mounts its owning private state scope."""
    manager, backend, client = _manager(tmp_path)

    run = await manager.run(_context(tmp_path, private=True), source="print('ok')\n")

    assert run.worker_key is not None
    assert backend.specs == [
        WorkerSpec(
            run.worker_key,
            private_agent_names=frozenset({"watcher"}),
            mirror_grantable_credentials=False,
            state_scope_worker_key="v1:default:user_agent:~@alice:example.test:watcher",
        ),
    ]
    assert client.launch_state_scope_worker_keys == ["v1:default:user_agent:~@alice:example.test:watcher"]


@pytest.mark.asyncio
async def test_private_user_scope_rejects_background_worker_before_persisting_run(tmp_path: Path) -> None:
    """A script worker must not project the broader requester scope as an agent-specific workspace."""
    manager, backend, client = _manager(tmp_path)

    with pytest.raises(ScriptRunManagerError, match=r"private\.per=user_agent"):
        await manager.run(
            _context(tmp_path, private=True, private_scope="user"),
            source="print('ok')\n",
        )

    assert manager.store.list_runs() == []
    assert backend.specs == []
    assert client.launched_run_ids == []


@pytest.mark.asyncio
async def test_worker_launch_rejects_missing_script_gateway_before_durable_work(tmp_path: Path) -> None:
    """A missing optional gateway disables script launch without breaking the rest of MindRoom."""
    manager, backend, _client = _manager(tmp_path)
    manager.gateway_url = ""

    with pytest.raises(ScriptRunManagerError, match="MINDROOM_SCRIPT_GATEWAY_URL"):
        await manager.run(_context(tmp_path), source="print('ok')\n")

    assert backend.specs == []
    assert manager.store.list_runs() == []


@pytest.mark.asyncio
async def test_unsafe_local_launch_rejects_uncontained_platform_before_durable_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsafe-local scripts fail closed when supervisor hard-crash containment is unavailable."""
    manager, backend, _client = _manager(tmp_path, mode="off")
    monkeypatch.setattr(manager_module, "background_script_supervision_supported", lambda: False)
    launch = AsyncMock(side_effect=_started)
    _fake_local_supervisor(monkeypatch, launch=launch)

    with pytest.raises(ScriptRunManagerError, match="Linux"):
        await manager.run(_context(tmp_path, mode="off"), source="print('ok')\n")

    launch.assert_not_awaited()
    assert backend.specs == []
    assert manager.store.list_runs() == []


@pytest.mark.asyncio
async def test_ambiguous_worker_launch_failure_retires_exact_worker_when_runner_is_unavailable(tmp_path: Path) -> None:
    """An unavailable runner falls back to exact worker retirement after an ambiguous launch."""
    manager, backend, client = _manager(tmp_path)
    client.launch_failure = RuntimeError("launch response lost")
    client.cancel_failures.append(RuntimeError("worker unavailable"))
    client.next_status = WorkerScriptStatus(state="running")

    with pytest.raises(RuntimeError, match="launch response lost"):
        await manager.run(_context(tmp_path), source="print('ok')\n")

    stored = manager.store.list_runs()[0]
    assert stored.state is ScriptRunState.INTERRUPTED
    assert stored.cancel_requested_at is not None
    assert client.cancel_forces == [True]
    assert client.cancelled_run_ids == [stored.run_id]
    assert backend.handles == {}
    assert len(backend.retired_worker_keys) == 2


@pytest.mark.asyncio
async def test_worker_launch_failure_fails_the_start_request_with_the_manager_error(tmp_path: Path) -> None:
    """A worker that rejects or loses a launch fails the requester's start with the one script request error."""
    manager, _backend, client = _manager(tmp_path)
    client.launch_failure = ScriptWorkerError("Worker script request failed: connection reset")

    with pytest.raises(ScriptRunManagerError, match="connection reset"):
        await manager.run(_context(tmp_path), source="print('ok')\n")


@pytest.mark.asyncio
async def test_worker_backend_failure_fails_the_start_request_with_the_manager_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend that cannot create the run's worker fails the requester's start with the one script request error."""
    manager, backend, _client = _manager(tmp_path)

    def refuse_worker(spec: WorkerSpec, **_kwargs: object) -> WorkerHandle:
        del spec
        msg = "Worker container could not be created."
        raise WorkerBackendError(msg)

    monkeypatch.setattr(backend, "ensure_worker", refuse_worker)

    with pytest.raises(ScriptRunManagerError, match="could not be created"):
        await manager.run(_context(tmp_path), source="print('ok')\n")

    assert manager.store.list_runs()[0].state is ScriptRunState.FAILED


@pytest.mark.asyncio
async def test_local_supervisor_that_cannot_start_fails_the_request_with_the_manager_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A primary supervisor that cannot start fails start, status, and reconciliation with the one script request error."""
    manager, _backend, _client = _manager(tmp_path, mode="local")
    context = _context(tmp_path, mode="local")

    def refuse_start() -> str:
        msg = "Shell supervisor did not become ready."
        raise ShellSupervisorStartupError(msg)

    monkeypatch.setattr(manager_module, "ensure_shell_supervisor", refuse_start)

    with pytest.raises(ScriptRunManagerError, match="did not become ready"):
        await manager.run(context, source="print('ok')\n")

    [failed] = manager.store.list_runs()
    assert failed.state is ScriptRunState.FAILED

    _fake_local_supervisor(monkeypatch)
    running = await manager.run(context, source="print('ok')\n")
    monkeypatch.setattr(manager_module, "ensure_shell_supervisor", refuse_start)

    with pytest.raises(ScriptRunManagerError, match="did not become ready"):
        await manager.status(context, run_id=running.run_id)
    with pytest.raises(ScriptRunManagerError, match="did not become ready"):
        await manager.reconcile_durable(run_id=running.run_id)


@pytest.mark.asyncio
async def test_worker_status_failure_fails_the_status_request_with_the_manager_error(tmp_path: Path) -> None:
    """An unreachable worker fails a status poll and a reconciliation with the one script request error."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    client.status_failures.append(ScriptWorkerError("Worker script request failed: timed out"))

    with pytest.raises(ScriptRunManagerError, match="timed out"):
        await manager.status(context, run_id=run.run_id)
    client.status_failures.append(ScriptWorkerError("Worker script request failed: timed out"))
    with pytest.raises(ScriptRunManagerError, match="timed out"):
        await manager.reconcile_durable(run_id=run.run_id)


@pytest.mark.asyncio
async def test_ambiguous_running_persistence_retires_exact_worker_when_runner_is_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A post-spawn durable update failure still retires the exact unreachable runner owner."""
    manager, backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    original_transition = manager.store.transition_run

    def fail_running_transition(run_id: str, *, state: ScriptRunState, **kwargs: object) -> ScriptRunRecord:
        if state is ScriptRunState.RUNNING:
            msg = "durable update failed"
            raise RuntimeError(msg)
        return original_transition(run_id, state=state, **kwargs)

    monkeypatch.setattr(manager.store, "transition_run", fail_running_transition)
    client.cancel_failures.append(RuntimeError("worker unavailable"))
    client.next_status = WorkerScriptStatus(state="running")

    with pytest.raises(RuntimeError, match="durable update failed"):
        await manager.run(context, source="print('ok')\n")

    stored = manager.store.list_runs()[0]
    assert stored.state is ScriptRunState.INTERRUPTED
    assert stored.cancel_requested_at is not None
    assert backend.handles == {}
    assert len(backend.retired_worker_keys) == 2


@pytest.mark.asyncio
async def test_post_spawn_store_read_failure_signals_local_process_before_failing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A durable read failure after local spawn must not orphan the supervised process."""
    manager, _backend, _client = _manager(tmp_path, mode="local")
    context = _context(tmp_path, mode="local")
    spawned = False
    failed_read = False
    original_get_run = manager.store.get_run

    async def launch_local(*args: object, **kwargs: object) -> ShellRunResult:
        nonlocal spawned
        spawned = True
        return await _started(*args, **kwargs)

    def fail_first_post_spawn_read(run_id: str) -> ScriptRunRecord:
        nonlocal failed_read
        if spawned and not failed_read:
            failed_read = True
            msg = "durable read failed"
            raise RuntimeError(msg)
        return original_get_run(run_id)

    signals = _fake_local_supervisor(monkeypatch, launch=launch_local)
    monkeypatch.setattr(manager.store, "get_run", fail_first_post_spawn_read)

    with pytest.raises(RuntimeError, match="durable read failed"):
        await manager.run(context, source="print('ok')\n")

    [stored] = manager.store.list_runs()
    assert stored.state is ScriptRunState.INTERRUPTED
    assert signals == [(_handle(stored.run_id), True)]


@pytest.mark.asyncio
async def test_local_status_reports_pending_cancellation_when_its_supervisor_falters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A supervisor error while confirming a cancellation leaves the run pending and reports its latest output."""
    manager, _backend, _client = _manager(tmp_path, mode="local")
    context = _context(tmp_path, mode="local")
    unavailable = "Error: Shell supervisor is unavailable: [Errno 111] Connection refused"
    status_replies = [
        ProcessStatus(state="error", message=unavailable),
        ProcessStatus(
            state="running",
            message="Status: RUNNING (PID 7, elapsed 1.0s)\nPartial output:\nstill working",
        ),
    ]

    _fake_local_supervisor(
        monkeypatch,
        kill=SignalResult(outcome="error", message=unavailable),
        check=lambda: status_replies.pop(0),
    )
    run = await manager.run(context, source="print('ok')\n")
    manager.store.request_cancel(run.run_id, reason="Cancellation requested by the owning agent.")

    status = await manager.status(context, run_id=run.run_id)

    assert status.run.state is ScriptRunState.RUNNING
    assert status.run.cancel_requested_at is not None
    assert status.output.endswith("still working")
    assert status_replies == []


def _unreachable_worker(client: _WorkerClient, backend: _WorkerBackend) -> None:
    """Make the run's worker refuse its signal and first status poll, and its backend refuse retirement."""
    client.cancel_failures.append(ScriptWorkerError("Worker script request failed: connection refused"))
    client.status_failures.append(ScriptWorkerError("Worker script request failed: timed out"))
    backend.retire_failures.append(WorkerBackendError("Worker container could not be removed."))


@pytest.mark.asyncio
async def test_worker_status_reports_pending_cancellation_when_its_worker_is_unreachable(
    tmp_path: Path,
) -> None:
    """A worker that cannot confirm a cancellation leaves the run pending and reports its latest output."""
    manager, backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    manager.store.request_cancel(run.run_id, reason="Cancellation requested by the owning agent.")
    _unreachable_worker(client, backend)
    client.next_status = WorkerScriptStatus(state="running", output="still working")

    status = await manager.status(context, run_id=run.run_id)

    assert status.run.state is ScriptRunState.RUNNING
    assert status.run.cancel_requested_at is not None
    assert status.output == "still working"


@pytest.mark.asyncio
async def test_status_reports_an_exited_run_whose_worker_could_not_be_removed_yet(
    tmp_path: Path,
) -> None:
    """A recorded exit is reported even when retiring the run's worker still fails; cleanup retries later."""
    manager, backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    manager.store.request_cancel(run.run_id, reason="Cancellation requested by the owning agent.")
    client.next_status = WorkerScriptStatus(state="exited", output="done", exit_code=-15)
    backend.retire_failures.append(WorkerBackendError("Worker container could not be removed."))

    status = await manager.status(context, run_id=run.run_id)

    assert status.run.finished_at is not None
    assert status.run.exit_code == -15
    assert status.output == "done"
    assert status.run.worker_key is not None


@pytest.mark.asyncio
async def test_unconfirmed_cancellation_fails_the_request_but_keeps_its_cause_for_reconciliation(
    tmp_path: Path,
) -> None:
    """The requester and lifecycle reconciliation see the manager's error, chained to the worker failure the run retries."""
    manager, backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    _unreachable_worker(client, backend)

    with pytest.raises(ScriptRunManagerError, match="connection refused"):
        await manager.cancel(context, run_id=run.run_id)

    _unreachable_worker(client, backend)
    with pytest.raises(ScriptRunManagerError, match="connection refused") as reconciliation:
        await manager.reconcile_durable(run_id=run.run_id)
    assert isinstance(reconciliation.value.__cause__, ScriptWorkerError)
    assert manager.store.get_run(run.run_id).state is ScriptRunState.RUNNING


async def _cancel_local_launch_after_spawn(
    manager: ScriptRunManager,
    context: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    *,
    check: ProcessStatus,
) -> list[tuple[str, bool]]:
    """Cancel one local launch while its first post-spawn store read is in flight; return the signals it sent."""
    spawned = False
    blocked_read = False
    read_entered = threading.Event()
    release_read = threading.Event()
    original_get_run = manager.store.get_run

    async def launch_local(*args: object, **kwargs: object) -> ShellRunResult:
        nonlocal spawned
        spawned = True
        return await _started(*args, **kwargs)

    def block_first_post_spawn_read(run_id: str) -> ScriptRunRecord:
        nonlocal blocked_read
        if spawned and not blocked_read:
            blocked_read = True
            read_entered.set()
            assert release_read.wait(timeout=SETTLE_TIMEOUT_SECONDS)
        return original_get_run(run_id)

    signals = _fake_local_supervisor(monkeypatch, launch=launch_local, check=check)
    monkeypatch.setattr(manager.store, "get_run", block_first_post_spawn_read)

    launch = asyncio.create_task(manager.run(context, source="print('ok')\n"))
    assert await asyncio.to_thread(read_entered.wait, SETTLE_TIMEOUT_SECONDS)
    launch.cancel()
    release_read.set()

    with pytest.raises(asyncio.CancelledError):
        await launch
    return signals


@pytest.mark.asyncio
async def test_post_spawn_task_cancellation_signals_local_process_before_propagating(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task cancellation after local spawn retains ownership until the process exits."""
    manager, _backend, _client = _manager(tmp_path, mode="local")
    context = _context(tmp_path, mode="local")
    signals = await _cancel_local_launch_after_spawn(
        manager,
        context,
        monkeypatch,
        check=ProcessStatus(state="exited", exit_code=-9),
    )

    [stored] = manager.store.list_runs()
    assert stored.state is ScriptRunState.INTERRUPTED
    assert signals == [(_handle(stored.run_id), True)]


@pytest.mark.asyncio
async def test_post_spawn_task_cancellation_keeps_an_unconfirmed_local_process_retryable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Task cancellation after local spawn cannot end a run whose process is not yet confirmed gone."""
    manager, _backend, _client = _manager(tmp_path, mode="local")
    context = _context(tmp_path, mode="local")
    signals = await _cancel_local_launch_after_spawn(
        manager,
        context,
        monkeypatch,
        check=ProcessStatus(state="running"),
    )

    [stored] = manager.store.list_runs()
    assert stored.state is ScriptRunState.STARTING
    assert stored.cancel_requested_at is not None
    assert stored.snapshot_locator is not None
    assert manager.broker.cancelled_runs == [stored.run_id]
    assert signals == [(_handle(stored.run_id), True)]


@pytest.mark.asyncio
async def test_launch_adopts_cancellation_that_finishes_before_running_transition(tmp_path: Path) -> None:
    """Launch completion cannot overwrite or error on a concurrently confirmed cancellation."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    client.launch_entered = asyncio.Event()
    client.launch_release = asyncio.Event()
    launch = asyncio.create_task(manager.run(context, source="print('ok')\n"))
    await client.launch_entered.wait()
    [starting] = manager.store.list_runs(include_finished=False)

    cancellation = asyncio.create_task(manager.cancel(context, run_id=starting.run_id, force=True))
    await _wait_for_cancel_request(manager, starting.run_id)
    assert cancellation.done() is False
    client.launch_release.set()
    launch_result, cancelled = await asyncio.gather(launch, cancellation)

    assert cancelled.state is ScriptRunState.CANCELLED
    assert launch_result.state is ScriptRunState.CANCELLED
    assert manager.store.get_run(starting.run_id).state is ScriptRunState.CANCELLED


@pytest.mark.asyncio
async def test_post_spawn_ambiguous_launch_preserves_authorization_interruption(tmp_path: Path) -> None:
    """Post-spawn cleanup derives terminal state from the earlier durable revocation reason."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    client.launch_entered = asyncio.Event()
    client.launch_release = asyncio.Event()
    launch = asyncio.create_task(manager.run(context, source="print('ok')\n"))
    await client.launch_entered.wait()
    [starting] = manager.store.list_runs(include_finished=False)
    manager.request_revocation(
        starting.run_id,
        reason="Script owner no longer has room-and-agent reply authorization.",
    )

    client.launch_release.set()
    launch_result = await launch

    assert launch_result.state is ScriptRunState.INTERRUPTED
    assert launch_result.cancellation_reason == "Script owner no longer has room-and-agent reply authorization."
    assert manager.store.get_run(starting.run_id).state is ScriptRunState.INTERRUPTED


@pytest.mark.asyncio
async def test_worker_launch_does_not_publish_running_after_unconfirmed_cancel(tmp_path: Path) -> None:
    """A spawned process with cancellation intent remains retryable instead of becoming running."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    client.launch_entered = asyncio.Event()
    client.launch_release = asyncio.Event()
    launch = asyncio.create_task(manager.run(context, source="print('ok')\n"))
    await client.launch_entered.wait()
    [starting] = manager.store.list_runs(include_finished=False)
    client.next_status = WorkerScriptStatus(state="running")

    cancellation = asyncio.create_task(manager.cancel(context, run_id=starting.run_id, force=True))
    await _wait_for_cancel_request(manager, starting.run_id)
    assert cancellation.done() is False
    client.launch_release.set()
    launch_result = await launch
    with pytest.raises(ScriptRunManagerError, match="not yet confirmed"):
        await cancellation

    assert launch_result.state is ScriptRunState.STARTING
    assert launch_result.cancel_requested_at is not None
    assert manager.store.get_run(starting.run_id).state is ScriptRunState.STARTING

    client.next_status = WorkerScriptStatus(state="exited", exit_code=-9)
    reconciled = await manager.reconcile_durable(run_id=starting.run_id)
    assert reconciled.state is ScriptRunState.CANCELLED


@pytest.mark.asyncio
async def test_worker_launch_stops_when_cancelled_before_worker_allocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation after durable creation prevents a later worker process spawn."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    created = threading.Event()
    release_create = threading.Event()
    original_create = manager.store.create_run

    def create_then_pause(run: ScriptRunRecord) -> None:
        original_create(run)
        created.set()
        assert release_create.wait(timeout=SETTLE_TIMEOUT_SECONDS)

    monkeypatch.setattr(manager.store, "create_run", create_then_pause)
    launch = asyncio.create_task(manager.run(context, source="print('ok')\n"))
    assert await asyncio.to_thread(created.wait, SETTLE_TIMEOUT_SECONDS)
    [starting] = manager.store.list_runs(include_finished=False)

    cancellation = asyncio.create_task(manager.cancel(context, run_id=starting.run_id, force=True))
    await _wait_for_cancel_request(manager, starting.run_id)
    maintenance = asyncio.create_task(manager.reconcile_durable(run_id=starting.run_id))
    await asyncio.sleep(0)
    assert cancellation.done() is False
    assert maintenance.done() is False
    release_create.set()
    launch_result, cancelled, reconciled = await asyncio.gather(launch, cancellation, maintenance)

    assert cancelled.state is ScriptRunState.CANCELLED
    assert reconciled.state is ScriptRunState.CANCELLED
    assert launch_result.state is ScriptRunState.CANCELLED
    assert client.launched_run_ids == []


@pytest.mark.asyncio
async def test_cancel_waits_for_blocked_worker_allocation_then_retires_returned_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation cannot terminalize before a concurrent allocator publishes and cleans its worker."""
    manager, backend, _client = _manager(tmp_path)
    context = _context(tmp_path)
    allocation_started = threading.Event()
    release_allocation = threading.Event()
    original_ensure_worker = backend.ensure_worker

    def blocked_ensure_worker(*args: object, **kwargs: object) -> WorkerHandle:
        allocation_started.set()
        assert release_allocation.wait(timeout=SETTLE_TIMEOUT_SECONDS)
        return original_ensure_worker(*args, **kwargs)

    monkeypatch.setattr(backend, "ensure_worker", blocked_ensure_worker)
    launch = asyncio.create_task(manager.run(context, source="print('ok')\n"))
    assert await asyncio.to_thread(allocation_started.wait, SETTLE_TIMEOUT_SECONDS)
    [starting] = manager.store.list_runs(include_finished=False)
    cancellation = asyncio.create_task(manager.cancel(context, run_id=starting.run_id, force=True))
    await asyncio.sleep(0)
    assert cancellation.done() is False

    release_allocation.set()
    await launch
    cancelled = await cancellation

    assert cancelled.state is ScriptRunState.CANCELLED
    assert cancelled.worker_key is None
    assert backend.handles == {}
    assert backend.retired_worker_keys == [starting.worker_key]


@pytest.mark.asyncio
async def test_status_and_maintenance_wait_for_worker_allocation_before_reconciling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary observation cannot use a stale pre-allocation record to retire a live run."""
    manager, backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    allocation_started = threading.Event()
    release_allocation = threading.Event()
    original_ensure_worker = backend.ensure_worker

    def blocked_ensure_worker(*args: object, **kwargs: object) -> WorkerHandle:
        allocation_started.set()
        assert release_allocation.wait(timeout=SETTLE_TIMEOUT_SECONDS)
        return original_ensure_worker(*args, **kwargs)

    monkeypatch.setattr(backend, "ensure_worker", blocked_ensure_worker)
    client.next_status = WorkerScriptStatus(state="running")
    launch = asyncio.create_task(manager.run(context, source="print('ok')\n"))
    assert await asyncio.to_thread(allocation_started.wait, SETTLE_TIMEOUT_SECONDS)
    [starting] = manager.store.list_runs(include_finished=False)
    status = asyncio.create_task(manager.status(context, run_id=starting.run_id))
    maintenance = asyncio.create_task(manager.reconcile_durable(run_id=starting.run_id))
    await asyncio.sleep(0)

    assert status.done() is False
    assert maintenance.done() is False
    release_allocation.set()
    launched, observed, reconciled = await asyncio.gather(launch, status, maintenance)

    assert launched.state is ScriptRunState.RUNNING
    assert observed.run.state is ScriptRunState.RUNNING
    assert reconciled.state is ScriptRunState.RUNNING
    assert backend.retired_worker_keys == []
    assert starting.worker_key in backend.handles


@pytest.mark.asyncio
async def test_rotated_worker_token_falls_back_to_exact_worker_retirement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An old runner auth failure cannot keep its durably revoked dedicated worker alive."""
    manager, backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")

    async def rejected_by_old_runner(*_args: object, **_kwargs: object) -> WorkerScriptStatus:
        message = "worker runner rejected the rotated token"
        raise RuntimeError(message)

    client.cancel_failures.append(RuntimeError("worker runner rejected the rotated token"))
    monkeypatch.setattr(client, "status", rejected_by_old_runner)

    cancelled = await manager.cancel(context, run_id=run.run_id, force=True)

    assert cancelled.state is ScriptRunState.CANCELLED
    assert backend.handles == {}
    assert run.worker_key is not None
    assert backend.retired_worker_keys == [run.worker_key, run.worker_key]
    assert cancelled.error == "Background script worker was retired after its runner became unavailable."


@pytest.mark.asyncio
async def test_local_cancel_waits_for_snapshot_write_and_removes_capability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancel after locator commit cannot leave a later-written local capability snapshot."""
    manager, _backend, _client = _manager(tmp_path, mode="local")
    context = _context(tmp_path, mode="local")
    write_started = threading.Event()
    release_write = threading.Event()
    original_write_snapshot = manager_module._write_snapshot

    def blocked_write_snapshot(*args: object, **kwargs: object) -> ScriptSnapshot:
        write_started.set()
        assert release_write.wait(timeout=SETTLE_TIMEOUT_SECONDS)
        return original_write_snapshot(*args, **kwargs)

    monkeypatch.setattr(manager_module, "_write_snapshot", blocked_write_snapshot)
    _fake_local_supervisor(monkeypatch, check=ProcessStatus(state="exited", exit_code=-15))
    launch = asyncio.create_task(manager.run(context, source="print('ok')\n"))
    assert await asyncio.to_thread(write_started.wait, SETTLE_TIMEOUT_SECONDS)
    [starting] = manager.store.list_runs(include_finished=False)
    assert starting.snapshot_locator is not None
    cancellation = asyncio.create_task(manager.cancel(context, run_id=starting.run_id, force=True))
    await asyncio.sleep(0)
    assert cancellation.done() is False

    release_write.set()
    await launch
    cancelled = await cancellation

    assert cancelled.state is ScriptRunState.CANCELLED
    assert cancelled.snapshot_locator is None
    assert not (context.runtime_paths.storage_root / starting.snapshot_locator).exists()


@pytest.mark.asyncio
async def test_task_cancellation_during_durable_reservation_finishes_as_interrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation cannot abandon a reservation whose durable write is still running."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    create_entered = threading.Event()
    release_create = threading.Event()
    create_finished = threading.Event()
    original_create = manager.store.create_run

    def blocked_create(run: ScriptRunRecord) -> None:
        create_entered.set()
        assert release_create.wait(timeout=SETTLE_TIMEOUT_SECONDS)
        original_create(run)
        create_finished.set()

    monkeypatch.setattr(manager.store, "create_run", blocked_create)
    launch = asyncio.create_task(manager.run(context, source="print('ok')\n"))
    assert await asyncio.to_thread(create_entered.wait, SETTLE_TIMEOUT_SECONDS)

    launch.cancel()
    await asyncio.sleep(0)
    cancellation_retained_ownership = not launch.done()
    release_create.set()
    assert await asyncio.to_thread(create_finished.wait, SETTLE_TIMEOUT_SECONDS)

    with pytest.raises(asyncio.CancelledError):
        await launch

    [stored] = manager.store.list_runs()
    assert cancellation_retained_ownership is True
    assert stored.state is ScriptRunState.INTERRUPTED
    assert manager.broker.cancelled_runs == [stored.run_id]
    assert client.launched_run_ids == []


@pytest.mark.asyncio
async def test_repeated_cancellation_cannot_abandon_durable_reservation_finalization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second cancellation must not detach cleanup after the reservation commits."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    create_entered = threading.Event()
    release_create = threading.Event()
    create_finished = threading.Event()
    finalization_entered = threading.Event()
    release_finalization = threading.Event()
    original_create = manager.store.create_run
    original_get = manager.store.get_run

    def blocked_create(run: ScriptRunRecord) -> None:
        create_entered.set()
        assert release_create.wait(timeout=SETTLE_TIMEOUT_SECONDS)
        original_create(run)
        create_finished.set()

    def blocked_finalization_get(run_id: str) -> ScriptRunRecord:
        finalization_entered.set()
        assert release_finalization.wait(timeout=SETTLE_TIMEOUT_SECONDS)
        return original_get(run_id)

    monkeypatch.setattr(manager.store, "create_run", blocked_create)
    monkeypatch.setattr(manager.store, "get_run", blocked_finalization_get)
    launch = asyncio.create_task(manager.run(context, source="print('ok')\n"))
    assert await asyncio.to_thread(create_entered.wait, SETTLE_TIMEOUT_SECONDS)

    launch.cancel()
    release_create.set()
    assert await asyncio.to_thread(create_finished.wait, SETTLE_TIMEOUT_SECONDS)
    assert await asyncio.to_thread(finalization_entered.wait, SETTLE_TIMEOUT_SECONDS)
    launch.cancel()
    await asyncio.sleep(0)
    repeated_cancellation_retained_ownership = not launch.done()
    release_finalization.set()

    with pytest.raises(asyncio.CancelledError):
        await launch

    [stored] = manager.store.list_runs()
    assert repeated_cancellation_retained_ownership is True
    assert stored.state is ScriptRunState.INTERRUPTED
    assert manager.broker.cancelled_runs == [stored.run_id]
    assert client.launched_run_ids == []


@pytest.mark.asyncio
async def test_preallocation_cancel_releases_capacity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A known-no-child cancellation terminalizes and releases run capacity."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    limits = ScriptRunLimits(max_concurrent_runs=1)
    created = threading.Event()
    release_create = threading.Event()
    original_create = manager.store.create_run

    def create_then_pause(run: ScriptRunRecord) -> None:
        original_create(run)
        created.set()
        assert release_create.wait(timeout=SETTLE_TIMEOUT_SECONDS)

    monkeypatch.setattr(manager.store, "create_run", create_then_pause)
    launch = asyncio.create_task(manager.run(context, source="print('ok')\n", limits=limits))
    assert await asyncio.to_thread(created.wait, SETTLE_TIMEOUT_SECONDS)
    [starting] = manager.store.list_runs(include_finished=False)

    cancellation = asyncio.create_task(manager.cancel(context, run_id=starting.run_id, force=True))
    await _wait_for_cancel_request(manager, starting.run_id)
    assert cancellation.done() is False
    release_create.set()
    launch_result, cancelled = await asyncio.gather(launch, cancellation)
    assert cancelled.state is ScriptRunState.CANCELLED
    assert launch_result.state is ScriptRunState.CANCELLED

    assert manager.store.get_run(starting.run_id).state is ScriptRunState.CANCELLED
    assert client.launched_run_ids == []
    replacement = await manager.run(context, source="print('ok')\n", limits=limits)
    assert replacement.state is ScriptRunState.RUNNING


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "interruption_reason",
    [
        "Script owner no longer has room-and-agent reply authorization.",
        "Worker configuration changed during configuration reload.",
        "MindRoom runtime restarted.",
    ],
)
async def test_worker_launch_rechecks_cancellation_after_worker_assignment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interruption_reason: str,
) -> None:
    """Lifecycle interruption during worker assignment prevents process spawn."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    worker_assigned = threading.Event()
    release_assignment = threading.Event()
    original_transition = manager.store.transition_run

    def transition_then_pause(run_id: str, *, state: ScriptRunState, **kwargs: object) -> ScriptRunRecord:
        result = original_transition(run_id, state=state, **kwargs)
        if state is ScriptRunState.STARTING and kwargs.get("worker_id") is not None:
            worker_assigned.set()
            assert release_assignment.wait(timeout=SETTLE_TIMEOUT_SECONDS)
        return result

    monkeypatch.setattr(manager.store, "transition_run", transition_then_pause)
    launch = asyncio.create_task(manager.run(context, source="print('ok')\n"))
    assert await asyncio.to_thread(worker_assigned.wait, SETTLE_TIMEOUT_SECONDS)
    [starting] = manager.store.list_runs(include_finished=False)
    manager.request_revocation(starting.run_id, reason=interruption_reason)
    release_assignment.set()
    launch_result = await launch

    assert launch_result.state is ScriptRunState.INTERRUPTED
    assert launch_result.cancellation_reason == interruption_reason
    assert client.launched_run_ids == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "interruption_reason",
    [
        "Script owner no longer has room-and-agent reply authorization.",
        "Worker configuration changed during configuration reload.",
        "MindRoom runtime restarted.",
    ],
)
async def test_worker_launch_rechecks_durable_intent_immediately_before_spawn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interruption_reason: str,
) -> None:
    """Lifecycle interruption during snapshot preparation prevents worker spawn."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    original_write_snapshot = manager_module._write_snapshot

    def snapshot_then_cancel(
        workspace: Path,
        run_id: str,
        *,
        source: bytes,
        token: str,
        fresh_attempt: bool,
    ) -> ScriptSnapshot:
        snapshot = original_write_snapshot(workspace, run_id, source=source, token=token, fresh_attempt=fresh_attempt)
        manager.store.request_cancel(run_id, reason=interruption_reason)
        return snapshot

    monkeypatch.setattr(manager_module, "_write_snapshot", snapshot_then_cancel)

    launch_result = await manager.run(context, source="print('ok')\n")

    assert launch_result.state is ScriptRunState.INTERRUPTED
    assert launch_result.cancellation_reason == interruption_reason
    assert client.launched_run_ids == []


@pytest.mark.asyncio
async def test_configured_worker_backend_is_used_without_execution_mode_override(tmp_path: Path) -> None:
    """An enabled primary worker backend remains the default when no mode override is authored."""
    manager, _backend, _client = _manager(tmp_path, mode=None)

    run = await manager.run(_context(tmp_path, mode=None), source="print('ok')\n")

    assert run.state is ScriptRunState.RUNNING
    assert run.worker_id == "worker-1"
    assert run.local_unsafe is False


@pytest.mark.asyncio
async def test_worker_lookup_is_offloaded_from_event_loop(tmp_path: Path) -> None:
    """Docker or Kubernetes worker discovery cannot block the primary event loop."""
    manager, backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    client.next_status = WorkerScriptStatus(state="running")
    event_loop_thread = threading.get_ident()

    await manager.status(context, run_id=run.run_id)

    assert backend.get_worker_thread_ids
    assert all(thread_id != event_loop_thread for thread_id in backend.get_worker_thread_ids)


def test_worker_workspace_symlink_cannot_escape_primary_storage(tmp_path: Path) -> None:
    """A worker workspace symlink cannot redirect private snapshots outside primary storage."""
    context = _context(tmp_path)
    state_root = context.runtime_paths.storage_root / "workers" / "worker-test"
    state_root.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (state_root / "workspace").symlink_to(outside, target_is_directory=True)
    worker = WorkerHandle(
        worker_id="worker-1",
        worker_key="user_agent:watcher:alice",
        endpoint="http://worker.test/api/sandbox-runner/execute",
        auth_token="worker-token",  # noqa: S106
        status="ready",
        backend_name="test",
        last_used_at=1.0,
        created_at=1.0,
        debug_metadata={"state_root": str(state_root)},
    )

    with pytest.raises(ScriptRunManagerError, match="inside its worker state root"):
        manager_module._worker_workspace(context, worker)


@pytest.mark.asyncio
async def test_cancel_revokes_before_signal_and_retires_force_killed_worker(tmp_path: Path) -> None:
    """Force cancellation revokes authority before retiring the worker that owns its token."""
    manager, backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")

    cancelled = await manager.cancel(context, run_id=run.run_id, force=True)

    assert client.cancel_observed_revocation is True
    assert cancelled.state is ScriptRunState.CANCELLED
    assert backend.retired_worker_keys == [run.worker_key]


@pytest.mark.asyncio
async def test_lifecycle_revoke_is_durable_and_cancels_broker_without_live_context(tmp_path: Path) -> None:
    """Lifecycle revocation needs no bot and closes broker ownership immediately."""
    manager, _backend, _client = _manager(tmp_path)
    run = await manager.run(_context(tmp_path), source="print('ok')\n")

    revoked = await manager.revoke(run.run_id, reason="Owning agent was removed.")

    assert revoked.cancel_requested_at is not None
    assert revoked.cancellation_reason == "Owning agent was removed."
    assert manager.broker.cancelled_runs[-1] == run.run_id


@pytest.mark.asyncio
async def test_graceful_cancel_escalates_and_confirms_exit_before_terminal_state(tmp_path: Path) -> None:
    """A process still running after SIGTERM receives SIGKILL before CANCELLED is durable."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    client.status_results = [
        WorkerScriptStatus(state="running"),
        WorkerScriptStatus(state="exited", exit_code=-9),
    ]

    cancelled = await manager.cancel(context, run_id=run.run_id)

    assert client.cancel_forces == [False, True]
    assert cancelled.state is ScriptRunState.CANCELLED
    assert cancelled.exit_code == -9


@pytest.mark.asyncio
async def test_broker_failure_does_not_skip_signal_and_status_retries_cancel(tmp_path: Path) -> None:
    """Revoked cancellation remains retryable when broker coordination fails after signaling."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    manager.broker.failures.append(RuntimeError("broker unavailable"))

    with pytest.raises(RuntimeError, match="broker unavailable"):
        await manager.cancel(context, run_id=run.run_id)

    pending = manager.store.get_run(run.run_id)
    assert pending.state is ScriptRunState.RUNNING
    assert pending.cancel_requested_at is not None
    assert client.cancel_forces == [False]

    status = await manager.status(context, run_id=run.run_id)

    assert status.run.state is ScriptRunState.CANCELLED
    assert client.cancel_forces == [False]


@pytest.mark.asyncio
async def test_status_preserves_durable_authorization_interruption_state(tmp_path: Path) -> None:
    """Status cannot rewrite an existing authorization revocation as owner cancellation."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    manager.request_revocation(
        run.run_id,
        reason="Script owner no longer has room-and-agent reply authorization.",
    )
    client.next_status = WorkerScriptStatus(state="exited", output="revoked", exit_code=-15)

    status = await manager.status(context, run_id=run.run_id)

    assert status.run.state is ScriptRunState.INTERRUPTED
    assert status.run.cancellation_reason == "Script owner no longer has room-and-agent reply authorization."
    assert status.output == "revoked"


@pytest.mark.asyncio
async def test_signal_failure_retires_exact_worker_and_confirms_cancellation(tmp_path: Path) -> None:
    """An unavailable runner falls back to exact dedicated-worker retirement."""
    manager, backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    client.cancel_failures.append(RuntimeError("worker unavailable"))
    client.next_status = WorkerScriptStatus(state="running")

    cancelled = await manager.cancel(context, run_id=run.run_id, force=True)

    assert cancelled.state is ScriptRunState.CANCELLED
    assert backend.handles == {}
    assert client.cancel_forces == [True]
    assert len(backend.retired_worker_keys) == 2


@pytest.mark.asyncio
async def test_status_reports_pending_cancellation_with_recent_output(tmp_path: Path) -> None:
    """An unconfirmed termination remains inspectable through the status control."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    client.next_status = WorkerScriptStatus(state="running", output="still stopping")

    with pytest.raises(ScriptRunManagerError, match="not yet confirmed"):
        await manager.cancel(context, run_id=run.run_id, force=True)

    status = await manager.status(context, run_id=run.run_id)

    assert status.run.state is ScriptRunState.RUNNING
    assert status.run.cancel_requested_at is not None
    assert status.output == "still stopping"


@pytest.mark.asyncio
async def test_worker_retirement_subsumes_snapshot_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A worker run retires its whole owned root without separately deleting its snapshot."""
    manager, backend, _client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")

    def unexpected_snapshot_cleanup(_root: Path, _locator: str) -> bool:
        message = "worker snapshot cleanup must be owned by worker retirement"
        raise AssertionError(message)

    monkeypatch.setattr(manager_module, "_remove_snapshot", unexpected_snapshot_cleanup)

    completed = await manager.cancel(context, run_id=run.run_id, force=True)

    assert completed.state is ScriptRunState.CANCELLED
    assert backend.retired_worker_keys == [run.worker_key]


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled_call", ["signal", "status"])
async def test_revoked_process_reconciliation_propagates_task_cancellation(
    tmp_path: Path,
    cancelled_call: str,
) -> None:
    """A cancelled lifecycle pass cannot defer cancellation as a signal error or retire a worker as runner failure."""
    manager, backend, client = _manager(tmp_path)
    run = await manager.run(_context(tmp_path), source="print('ok')\n")
    manager.store.request_cancel(run.run_id, reason="runtime reload")
    if cancelled_call == "signal":
        client.cancel_failures.append(asyncio.CancelledError())
    else:
        client.status_failures.append(asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await manager.reconcile_revoked_process(run_id=run.run_id)

    assert client.status_run_ids == ([] if cancelled_call == "signal" else [run.run_id])
    assert backend.retired_worker_keys == []
    assert manager.store.get_run(run.run_id).finished_at is None


@pytest.mark.asyncio
async def test_ambiguous_launch_preservation_propagates_task_cancellation(tmp_path: Path) -> None:
    """Cancellation while preserving an ambiguous launch must reach the outer finalizer."""
    manager, _backend, client = _manager(tmp_path)
    client.launch_failure = RuntimeError("launch response lost")
    client.cancel_failures.append(asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        await manager.run(_context(tmp_path), source="print('ok')\n")

    [stored] = manager.store.list_runs()
    assert stored.state is ScriptRunState.INTERRUPTED
    assert client.status_run_ids == []


@pytest.mark.asyncio
async def test_worker_retirement_failure_leaves_observed_exit_nonterminal_for_retry(
    tmp_path: Path,
) -> None:
    """A confirmed exit cannot become terminal until exact worker retirement succeeds."""
    manager, backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    client.next_status = WorkerScriptStatus(state="exited", output="finished", exit_code=0)
    backend.retire_failures.append(RuntimeError("retirement unavailable"))
    with pytest.raises(RuntimeError, match="retirement unavailable"):
        await manager.reconcile_durable(run_id=run.run_id)

    pending = manager.store.get_run(run.run_id)
    assert pending.state is ScriptRunState.RUNNING
    assert pending.cancel_requested_at is not None
    assert pending.finished_at is not None
    assert pending.output == "finished"

    completed = await manager.reconcile_durable(run_id=run.run_id)
    assert completed.state is ScriptRunState.EXITED
    assert backend.retired_worker_keys == [run.worker_key]


def test_snapshot_cleanup_does_not_follow_parent_swap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replacing a checked run directory cannot redirect capability deletion."""
    workspace = tmp_path / "workspace"
    run_dir = workspace / ".mindroom" / "script-runs" / "run-race"
    run_dir.mkdir(parents=True)
    (run_dir / "capability").write_text("original", encoding="utf-8")
    outside_run = tmp_path / "outside-run"
    outside_run.mkdir()
    outside_token = outside_run / "capability"
    outside_token.write_text("outside", encoding="utf-8")
    saved_run_dir = run_dir.with_name("run-race-saved")
    original_stat = os.stat
    swapped = False

    def swap_directory() -> None:
        nonlocal swapped
        run_dir.rename(saved_run_dir)
        run_dir.symlink_to(outside_run, target_is_directory=True)
        swapped = True

    def swap_before_descriptor_stat(
        path: str,
        *,
        dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> os.stat_result:
        if path == "run-race" and dir_fd is not None and not swapped:
            swap_directory()
        return original_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(os, "stat", swap_before_descriptor_stat)

    cleaned = manager_module._remove_snapshot(
        tmp_path,
        "workspace/.mindroom/script-runs/run-race",
    )

    assert cleaned is False
    assert swapped is True
    assert outside_token.read_text(encoding="utf-8") == "outside"


def test_snapshot_cleanup_removes_nested_content_and_partial_snapshot_without_following_symlinks(
    tmp_path: Path,
) -> None:
    """Run-owned nested content is removed without traversing a symlink outside the snapshot."""
    workspace = tmp_path / "workspace"
    directory_token = workspace / ".mindroom" / "script-runs" / "run-directory" / "capability"
    directory_token.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "keep.txt"
    outside_file.write_text("keep", encoding="utf-8")
    (directory_token / "outside-link").symlink_to(outside, target_is_directory=True)
    (directory_token / "nested.txt").write_text("remove", encoding="utf-8")
    partial_run = workspace / ".mindroom" / "script-runs" / "run-partial"
    partial_run.mkdir()

    directory_cleaned = manager_module._remove_snapshot(
        tmp_path,
        "workspace/.mindroom/script-runs/run-directory",
    )
    partial_cleaned = manager_module._remove_snapshot(
        tmp_path,
        "workspace/.mindroom/script-runs/run-partial",
    )

    assert directory_cleaned is True
    assert partial_cleaned is True
    assert not directory_token.parent.exists()
    assert not partial_run.exists()
    assert outside_file.read_text(encoding="utf-8") == "keep"


@pytest.mark.asyncio
async def test_partial_snapshot_cleanup_preserves_original_launch_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A token-write failure remains the launch error after partial snapshot cleanup."""
    manager, _backend, _client = _manager(tmp_path)
    original_write = write_file_within_root
    calls = 0

    def fail_token_write(root: Path, relative_path: Path, payload: bytes, **kwargs: object) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            message = "token write denied"
            raise PermissionError(message)
        original_write(root, relative_path, payload, **kwargs)

    monkeypatch.setattr(manager_module, "write_file_within_root", fail_token_write)

    with pytest.raises(PermissionError, match="token write denied"):
        await manager.run(_context(tmp_path), source="print('ok')\n")


@pytest.mark.asyncio
async def test_controls_hide_runs_from_other_requesters(tmp_path: Path) -> None:
    """Run lookup is both requester- and agent-scoped and fails as not found."""
    manager, _backend, _client = _manager(tmp_path)
    run = await manager.run(_context(tmp_path), source="print('ok')\n")

    with pytest.raises(ScriptRunManagerError, match="not found"):
        await manager.status(_context(tmp_path, requester_id="@bob:example.test"), run_id=run.run_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("escape", ["traversal", "inner_traversal", "absolute", "linked_directory"])
async def test_source_path_must_be_regular_and_workspace_contained(tmp_path: Path, escape: str) -> None:
    """Path launch refuses every path that would read a file outside the workspace."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    workspace = agent_workspace_root_path(context.runtime_paths.storage_root, "watcher")
    workspace.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("print('outside')\n", encoding="utf-8")
    (workspace / "linked").symlink_to(outside, target_is_directory=True)
    path = {
        "traversal": "../../../outside/secret.py",
        "inner_traversal": "linked/../../../../outside/secret.py",
        "absolute": str(outside / "secret.py"),
        "linked_directory": "linked/secret.py",
    }[escape]

    with pytest.raises(ScriptRunManagerError):
        await manager.run(context, path=path)

    assert manager.store.list_runs() == []
    assert client.launched_run_ids == []


@pytest.mark.asyncio
async def test_source_path_is_snapshotted_before_launch(tmp_path: Path) -> None:
    """A contained workspace file is copied so later source edits cannot change the run."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    workspace = agent_workspace_root_path(context.runtime_paths.storage_root, "watcher")
    workspace.mkdir(parents=True, exist_ok=True)
    original = workspace / "watch.py"
    original.write_text("print('ok')\n", encoding="utf-8")

    run = await manager.run(context, path="watch.py")
    original.write_text("print('changed')\n", encoding="utf-8")

    snapshot, _token = client.launch_paths[run.run_id]
    assert snapshot.read_text(encoding="utf-8") == "print('ok')\n"


@pytest.mark.asyncio
async def test_source_path_symlink_leaf_cannot_redirect_snapshot(tmp_path: Path) -> None:
    """A source leaf linked to an outside file is refused by the no-follow open instead of read."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    workspace = agent_workspace_root_path(context.runtime_paths.storage_root, "watcher")
    workspace.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside.py"
    outside.write_text("print('outside')\n", encoding="utf-8")
    (workspace / "watch.py").symlink_to(outside)

    with pytest.raises(ScriptRunManagerError):
        await manager.run(context, path="watch.py")

    assert manager.store.list_runs() == []
    assert client.launched_run_ids == []


@pytest.mark.asyncio
async def test_source_limit_and_exactly_one_input_are_enforced(tmp_path: Path) -> None:
    """Launch rejects ambiguous or oversized source before creating durable state."""
    manager, _backend, _client = _manager(tmp_path)
    context = _context(tmp_path)

    with pytest.raises(ScriptRunManagerError, match="exactly one"):
        await manager.run(context, source="print(1)", path="watch.py")
    with pytest.raises(ScriptRunManagerError, match=str(launch_contract.MAX_SOURCE_BYTES)):
        await manager.run(context, source="x" * (launch_contract.MAX_SOURCE_BYTES + 1))

    assert manager.store.list_runs() == []


@pytest.mark.asyncio
async def test_concurrency_limit_is_scoped_to_owner_agent_and_worker(tmp_path: Path) -> None:
    """An owner cannot exceed active runs on one agent worker, while another owner can launch."""
    manager, _backend, _client = _manager(tmp_path)
    limits = ScriptRunLimits(max_concurrent_runs=1)
    await manager.run(_context(tmp_path), source="print('ok')\n", limits=limits)

    with pytest.raises(ScriptRunManagerError, match="concurrent"):
        await manager.run(_context(tmp_path), source="print('ok')\n", limits=limits)

    bob = await manager.run(
        _context(tmp_path, requester_id="@bob:example.test"),
        source="print('ok')\n",
        limits=limits,
    )
    assert bob.state is ScriptRunState.RUNNING


@pytest.mark.asyncio
async def test_slow_worker_launch_does_not_block_an_independent_reservation(tmp_path: Path) -> None:
    """Remote launch latency should not hold the process-wide capacity lock."""
    manager, _backend, client = _manager(tmp_path)
    client.launch_entered = asyncio.Event()
    client.second_launch_entered = asyncio.Event()
    client.launch_release = asyncio.Event()
    first = asyncio.create_task(manager.run(_context(tmp_path), source="print('ok')\n"))
    await client.launch_entered.wait()

    second = asyncio.create_task(
        manager.run(
            _context(tmp_path, requester_id="@bob:example.test"),
            source="print('ok')\n",
        ),
    )
    await asyncio.wait_for(client.second_launch_entered.wait(), timeout=SETTLE_TIMEOUT_SECONDS)

    try:
        assert len(client.launched_run_ids) == 2
    finally:
        client.launch_release.set()
        await asyncio.gather(first, second)


@pytest.mark.asyncio
async def test_owned_run_lookup_runs_off_the_event_loop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Frequent status reads must not execute SQLite work on the request loop."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    client.next_status = WorkerScriptStatus(state="running", output="ready")
    main_thread = threading.get_ident()
    lookup_threads: list[int] = []
    original_get_run = manager.store.get_run

    def recording_get_run(run_id: str) -> ScriptRunRecord:
        lookup_threads.append(threading.get_ident())
        return original_get_run(run_id)

    monkeypatch.setattr(manager.store, "get_run", recording_get_run)

    status = await manager.status(context, run_id=run.run_id)

    assert status.output == "ready"
    assert lookup_threads
    assert main_thread not in lookup_threads


@pytest.mark.asyncio
async def test_reconcile_records_exit_and_retires_exact_worker(tmp_path: Path) -> None:
    """Terminal reconciliation retains output and cleans all exact process ownership."""
    manager, backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    client.next_status = WorkerScriptStatus(state="exited", output="done", exit_code=0)

    reconciled = await manager.reconcile_durable(run_id=run.run_id)
    later_status = await manager.status(context, run_id=run.run_id)

    assert reconciled.state is ScriptRunState.EXITED
    assert reconciled.output == "done"
    assert later_status.output == "done"
    assert manager.broker.cancelled_runs == [run.run_id]
    assert manager.broker.cancelled_states == [ScriptRunState.RUNNING]
    assert backend.retired_worker_keys == [run.worker_key]


@pytest.mark.asyncio
async def test_terminal_output_is_bounded_to_the_latest_utf8_tail(tmp_path: Path) -> None:
    """Durable terminal output retains a bounded, valid UTF-8 tail for later status reads."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    client.next_status = WorkerScriptStatus(
        state="exited",
        output=f"discard-me:{'x' * (64 * 1024)}:tail",
        exit_code=0,
    )

    reconciled = await manager.reconcile_durable(run_id=run.run_id)
    later_status = await manager.status(context, run_id=run.run_id)

    assert len(reconciled.output.encode("utf-8")) <= 64 * 1024
    assert reconciled.output.endswith(":tail")
    assert "discard-me" not in reconciled.output
    assert later_status.output == reconciled.output


@pytest.mark.asyncio
async def test_terminal_failure_error_is_bounded_with_its_output(tmp_path: Path) -> None:
    """Verbose stderr cannot prevent a failed process from reaching a durable terminal state."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    client.next_status = WorkerScriptStatus(
        state="exited",
        output=f"discard-me:{'x' * (64 * 1024)}:tail",
        exit_code=1,
    )

    reconciled = await manager.reconcile_durable(run_id=run.run_id)

    assert reconciled.state is ScriptRunState.FAILED
    assert reconciled.error is not None
    assert len(reconciled.error.encode("utf-8")) <= 64 * 1024
    assert reconciled.error.endswith(":tail")


def test_runtime_limit_is_measured_against_the_current_time(tmp_path: Path) -> None:
    """Unless a test sets it, a run's maximum runtime is measured against the current UTC time."""
    manager, _backend, _client = _manager(tmp_path)

    before = datetime.now(UTC)
    measured = manager.clock()

    assert before <= measured <= datetime.now(UTC)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["reconcile", "status"])
async def test_an_expired_run_is_revoked_before_its_worker_is_signalled(tmp_path: Path, entry: str) -> None:
    """An expired run is revoked and broker-cancelled before its worker receives a signal, also when its owner asks."""
    manager, _backend, client = _manager(tmp_path)
    context = _context(tmp_path)
    run = await manager.run(context, source="print('ok')\n")
    started = datetime.fromisoformat(run.started_at or run.created_at)
    manager.clock = lambda: started + timedelta(seconds=run.max_runtime_seconds)

    if entry == "status":
        reconciled = (await manager.status(context, run_id=run.run_id)).run
    else:
        reconciled = await manager.reconcile_durable(run_id=run.run_id)

    assert reconciled.state is ScriptRunState.INTERRUPTED
    assert reconciled.cancellation_reason == "Background script maximum runtime exceeded."
    assert manager.broker.cancelled_runs == [run.run_id]
    assert client.cancel_forces == [False]


@pytest.mark.asyncio
async def test_process_only_reconciliation_does_not_rescan_broker_after_trusted_revocation(tmp_path: Path) -> None:
    """Reload closes broker ownership once before process-only reconciliation."""
    manager, _backend, client = _manager(tmp_path)
    run = await manager.run(_context(tmp_path), source="print('ok')\n")
    client.next_status = WorkerScriptStatus(state="exited", exit_code=-15)

    await manager.revoke(run.run_id, reason="Owning agent was removed by configuration reload.")
    reconciled = await manager.reconcile_durable(run_id=run.run_id, broker_revoked=True)

    assert reconciled.state is ScriptRunState.INTERRUPTED
    assert manager.broker.cancelled_runs == [run.run_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["docker", "kubernetes"])
@pytest.mark.parametrize("execution_mode", ["off", "local", "disabled"])
async def test_explicit_local_mode_uses_existing_supervisor_and_marks_run_unsafe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    execution_mode: str,
) -> None:
    """Only an explicit disabled-sandbox mode may launch through the primary shell supervisor."""
    manager, _backend, _client = _manager(tmp_path, mode=execution_mode, backend=backend)
    context = _context(tmp_path, mode=execution_mode, backend=backend)
    observed: dict[str, object] = {}

    async def launch_local(
        socket_path: str,
        *,
        namespace: str,
        argv: list[str],
        env: dict[str, str],
        cwd: str | None,
        tail: int,
        handle: str | None = None,
        max_runtime_seconds: float | None = None,
    ) -> ShellRunResult:
        assert max_runtime_seconds is not None
        assert max_runtime_seconds > 0
        observed.update(
            socket_path=socket_path,
            namespace=namespace,
            argv=argv,
            env=env,
            cwd=cwd,
            tail=tail,
            handle=handle,
        )
        assert handle is not None
        starting = manager.store.list_runs(include_finished=False)[0]
        assert handle == _handle(starting.run_id)
        return ShellRunResult(message="Started background process", handle=handle)

    _fake_local_supervisor(monkeypatch, launch=launch_local)

    run = await manager.run(context, source="print('ok')\n")

    assert run.local_unsafe is True
    assert run.worker_id is None
    assert run.worker_key is None
    assert observed["handle"] == _handle(run.run_id)
    assert observed["socket_path"] == "/control/shell.sock"
    assert observed["namespace"] == f"script:local:{run.run_id}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "path"),
    [
        ("print('ok')\n", None),
        (None, "watch.py"),
    ],
)
async def test_local_snapshot_workspace_resolution_does_not_block_the_event_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str | None,
    path: str | None,
) -> None:
    """Both script source flows must resolve blocking private workspaces off the request loop."""
    manager, _backend, _client = _manager(tmp_path, mode="local")
    context = _context(tmp_path, mode="local")
    loop = asyncio.get_running_loop()
    workspace = agent_workspace_root_path(context.runtime_paths.storage_root, context.agent_name)
    resolution_saw_loop_running: list[bool] = []
    if path is not None:
        workspace.mkdir(parents=True)
        (workspace / path).write_text("print('ok')\n", encoding="utf-8")

    def blocking_workspace(_context: ToolRuntimeContext, *, create: bool = False) -> Path:
        del create
        resolution_saw_loop_running.append(loop_runs_while_blocked(loop))
        return workspace

    monkeypatch.setattr(ToolRuntimeContext, "agent_workspace_root", blocking_workspace)
    _fake_local_supervisor(monkeypatch)

    run = await manager.run(context, source=source, path=path)

    assert run.state is ScriptRunState.RUNNING
    assert resolution_saw_loop_running == [True] * (1 if source is not None else 2)


@pytest.mark.asyncio
async def test_local_launch_rechecks_durable_intent_immediately_before_spawn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A durable cancellation committed during snapshot preparation prevents local spawn."""
    manager, _backend, _client = _manager(tmp_path, mode="local")
    context = _context(tmp_path, mode="local")
    original_write_snapshot = manager_module._write_snapshot
    launch_calls: list[str] = []

    def snapshot_then_cancel(
        workspace: Path,
        run_id: str,
        *,
        source: bytes,
        token: str,
        fresh_attempt: bool,
    ) -> ScriptSnapshot:
        snapshot = original_write_snapshot(workspace, run_id, source=source, token=token, fresh_attempt=fresh_attempt)
        manager.store.request_cancel(run_id, reason="cancelled during snapshot")
        return snapshot

    async def launch_local(*_args: object, **_kwargs: object) -> ShellRunResult:
        launch_calls.append("called")
        return ShellRunResult(message="unexpected launch")

    monkeypatch.setattr(manager_module, "_write_snapshot", snapshot_then_cancel)
    _fake_local_supervisor(monkeypatch, launch=launch_local)

    launch_result = await manager.run(context, source="print('ok')\n")

    assert launch_result.state is ScriptRunState.CANCELLED
    assert launch_calls == []


@pytest.mark.asyncio
async def test_ambiguous_local_launch_failure_remains_retryable_until_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unconfirmed local launch owner stays nonterminal for another signal attempt."""
    manager, _backend, _client = _manager(tmp_path, mode="local")
    context = _context(tmp_path, mode="local")
    termination_confirmed = False

    async def failed_launch(*_args: object, **_kwargs: object) -> ShellRunResult:
        message = "launch response lost"
        raise RuntimeError(message)

    signals = _fake_local_supervisor(
        monkeypatch,
        launch=failed_launch,
        check=lambda: (
            ProcessStatus(state="exited", exit_code=-9) if termination_confirmed else ProcessStatus(state="running")
        ),
    )

    with pytest.raises(RuntimeError, match="launch response lost"):
        await manager.run(context, source="print('ok')\n")

    stored = manager.store.list_runs()[0]
    assert stored.state is ScriptRunState.STARTING
    assert stored.cancel_requested_at is not None
    assert signals == [(_handle(stored.run_id), True)]

    termination_confirmed = True
    reconciled = await manager.reconcile_durable(run_id=stored.run_id)

    assert reconciled.state is ScriptRunState.INTERRUPTED
    assert signals == [(_handle(stored.run_id), True), (_handle(stored.run_id), False)]


@pytest.mark.asyncio
async def test_local_launch_adopts_cancellation_before_running_transition(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local launch completion cannot overwrite a concurrently confirmed cancellation."""
    manager, _backend, _client = _manager(tmp_path, mode="local")
    context = _context(tmp_path, mode="local")
    launch_entered = asyncio.Event()
    launch_release = asyncio.Event()

    async def launch_local(*args: object, **kwargs: object) -> ShellRunResult:
        launch_entered.set()
        await launch_release.wait()
        return await _started(*args, **kwargs)

    _fake_local_supervisor(monkeypatch, launch=launch_local)

    launch = asyncio.create_task(manager.run(context, source="print('ok')\n"))
    await launch_entered.wait()
    [starting] = manager.store.list_runs(include_finished=False)
    cancellation = asyncio.create_task(manager.cancel(context, run_id=starting.run_id, force=True))
    await _wait_for_cancel_request(manager, starting.run_id)
    assert cancellation.done() is False
    launch_release.set()

    launch_result, cancelled = await asyncio.gather(launch, cancellation)
    assert cancelled.state is ScriptRunState.CANCELLED
    assert launch_result.state is ScriptRunState.CANCELLED
    assert manager.store.get_run(starting.run_id).state is ScriptRunState.CANCELLED


@pytest.mark.asyncio
async def test_local_launch_does_not_publish_running_after_unconfirmed_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A local process with cancellation intent remains retryable instead of becoming running."""
    manager, _backend, _client = _manager(tmp_path, mode="local")
    context = _context(tmp_path, mode="local")
    launch_entered = asyncio.Event()
    launch_release = asyncio.Event()
    process_exited = False

    async def launch_local(*args: object, **kwargs: object) -> ShellRunResult:
        launch_entered.set()
        await launch_release.wait()
        return await _started(*args, **kwargs)

    _fake_local_supervisor(
        monkeypatch,
        launch=launch_local,
        check=lambda: ProcessStatus(state="exited", exit_code=-9) if process_exited else ProcessStatus(state="running"),
    )

    launch = asyncio.create_task(manager.run(context, source="print('ok')\n"))
    await launch_entered.wait()
    [starting] = manager.store.list_runs(include_finished=False)
    cancellation = asyncio.create_task(manager.cancel(context, run_id=starting.run_id, force=True))
    await _wait_for_cancel_request(manager, starting.run_id)
    assert cancellation.done() is False
    launch_release.set()
    launch_result = await launch
    with pytest.raises(ScriptRunManagerError, match="not yet confirmed"):
        await cancellation

    assert launch_result.state is ScriptRunState.STARTING
    assert launch_result.cancel_requested_at is not None

    process_exited = True
    reconciled = await manager.reconcile_durable(run_id=starting.run_id)
    assert reconciled.state is ScriptRunState.CANCELLED


@pytest.mark.parametrize("planted", ["linked_mindroom_dir", "linked_script_runs_dir"])
def test_snapshot_write_refuses_linked_workspace_directories(tmp_path: Path, planted: str) -> None:
    """A run snapshot and its capability never land where a planted workspace link points."""
    workspace = tmp_path / "workspace"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    workspace.mkdir()
    if planted == "linked_mindroom_dir":
        (workspace / ".mindroom").symlink_to(elsewhere, target_is_directory=True)
    else:
        (workspace / ".mindroom").mkdir()
        (workspace / ".mindroom" / "script-runs").symlink_to(elsewhere, target_is_directory=True)

    with pytest.raises(OSError, match=r"Too many levels|Not a directory"):
        manager_module._write_snapshot(workspace, f"script-{'a' * 32}", source=b"print('ok')\n", token="secret")  # noqa: S106

    assert list(elsewhere.iterdir()) == []


async def _settled_status(
    manager: ScriptRunManager,
    context: ToolRuntimeContext,
    run_id: str,
    *,
    until: Callable[[ScriptRunStatus], bool],
) -> ScriptRunStatus:
    deadline = asyncio.get_running_loop().time() + SETTLE_TIMEOUT_SECONDS
    while True:
        status = await manager.status(context, run_id=run_id)
        if until(status) or asyncio.get_running_loop().time() >= deadline:
            return status
        await asyncio.sleep(0.05)


@pytest.mark.asyncio
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Background scripts need Linux process groups.")
async def test_unsafe_local_runs_launch_report_and_stop_through_a_real_supervisor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsafe-local runs go through the real shim and supervisor for launch, status, cancellation, exit, and loss."""
    supervisor = shell_supervisor_module._ShellSupervisorManager()
    monkeypatch.setattr(shell_supervisor_module, "_manager", supervisor)
    manager, _backend, _client = _manager(tmp_path, mode="local")
    manager.cancellation_grace_seconds = SETTLE_TIMEOUT_SECONDS
    manager.cancellation_poll_interval_seconds = 0.05
    context = _context(tmp_path, mode="local")
    try:
        sleeper = await manager.run(context, source="import time\nprint('ready', flush=True)\ntime.sleep(60)\n")
        assert sleeper.state is ScriptRunState.RUNNING
        running = await _settled_status(manager, context, sleeper.run_id, until=lambda status: "ready" in status.output)
        assert running.run.state is ScriptRunState.RUNNING
        assert running.output.startswith("Status: RUNNING")
        cancelled = await manager.cancel(context, run_id=sleeper.run_id)
        assert cancelled.state is ScriptRunState.CANCELLED
        assert cancelled.snapshot_locator is None

        finisher = await manager.run(context, source="print('done', flush=True)\n")
        exited = await _settled_status(
            manager,
            context,
            finisher.run_id,
            until=lambda status: status.run.state is not ScriptRunState.RUNNING,
        )
        assert exited.run.state is ScriptRunState.EXITED
        assert exited.run.exit_code == 0
        assert "done" in exited.output

        orphan = await manager.run(context, source="import time\ntime.sleep(60)\n")
        supervisor.shutdown()
        replacement = shell_supervisor_module._ShellSupervisorManager()
        monkeypatch.setattr(shell_supervisor_module, "_manager", replacement)
        supervisor = replacement
        lost = await manager.status(context, run_id=orphan.run_id)
        assert lost.run.state is ScriptRunState.INTERRUPTED
        assert lost.run.error == SUPERVISOR_UNAVAILABLE
        assert lost.run.output == ""
    finally:
        supervisor.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("run_locator", "backend_locator"),
    [("locator-a", "locator-b"), (None, None)],
    ids=["other_backend", "no_locator"],
)
async def test_worker_backend_is_only_the_backend_that_owns_the_run(
    tmp_path: Path,
    run_locator: str | None,
    backend_locator: str | None,
) -> None:
    """A run another backend owns, or one with no recorded backend, has no worker backend."""
    manager, backend, _client = _manager(tmp_path)
    run = await manager.run(_context(tmp_path), source="print('ok')\n")
    assert manager.worker_backend_for(run) is backend

    backend.cleanup_locator = backend_locator

    assert manager.worker_backend_for(replace(run, worker_backend_locator=run_locator)) is None


@pytest.mark.asyncio
async def test_cleanup_retires_a_worker_only_through_the_backend_that_owns_it(tmp_path: Path) -> None:
    """An exited run keeps its worker and stays retryable until the backend that owns the worker is published again."""
    manager, backend, _client = _manager(tmp_path)
    run = await manager.run(_context(tmp_path), source="print('ok')\n")
    _observe_exit(manager.store, run.run_id)
    backend.cleanup_locator = "locator-b"

    with pytest.raises(ScriptRunManagerError, match="backend is unavailable; retry cleanup"):
        await manager.reconcile_durable(run_id=run.run_id)

    assert backend.retired_worker_keys == []
    assert manager.store.get_run(run.run_id).state is ScriptRunState.RUNNING
    backend.cleanup_locator = "locator-a"
    assert (await manager.reconcile_durable(run_id=run.run_id)).state is ScriptRunState.EXITED
    assert backend.retired_worker_keys == [run.worker_key]


@pytest.mark.asyncio
async def test_cleanup_refuses_a_worker_key_another_run_owns(tmp_path: Path) -> None:
    """A run recorded with another run's worker key cannot retire that worker."""
    manager, backend, _client = _manager(tmp_path)
    owner = await manager.run(_context(tmp_path), source="print('ok')\n")
    intruder = manager.store.create_run(
        replace(owner, run_id=f"script-{'1' * 32}", state=ScriptRunState.STARTING, started_at=None),
    )
    _observe_exit(manager.store, intruder.run_id)

    with pytest.raises(ScriptRunManagerError, match="ownership is invalid"):
        await manager.reconcile_durable(run_id=intruder.run_id)

    assert backend.retired_worker_keys == []
    assert owner.worker_key in backend.handles


def _observe_exit(store: ScriptRunStore, run_id: str) -> None:
    store.record_process_exit(
        run_id,
        exit_code=0,
        error=None,
        output="",
        cancellation_reason=PROCESS_EXIT_OBSERVED,
    )


@pytest.mark.asyncio
async def test_launch_binds_a_backend_default_profile_when_none_is_requested(tmp_path: Path) -> None:
    """A launch that names no profile gets the backend's own default, whichever profile that is."""
    manager, backend, _client = _manager(tmp_path)
    manager.worker_backend = _ProfiledWorkerBackend(
        store=manager.store,
        runtime_paths=backend.runtime_paths,
        resource_profiles=replace(_profiles(), default_profile="standard"),
    )

    run = await manager.run(_context(tmp_path), source="print('ok')\n")

    assert run.resource_profile == "standard"
    assert run.resource_limits == {"cpu": "1", "memory": "2Gi"}


@pytest.mark.asyncio
async def test_unsafe_local_launch_rejects_a_resource_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A primary-process run cannot claim resource bounds nothing would enforce."""
    manager, _backend, _client = _manager(tmp_path, mode="local")
    _fake_local_supervisor(monkeypatch)

    with pytest.raises(ScriptRunManagerError, match="Resource profiles require a worker backend"):
        await manager.run(_context(tmp_path, mode="local"), source="print('ok')\n", resource_profile="small")

    assert manager.store.list_runs() == []


@pytest.mark.asyncio
async def test_source_limit_admits_exactly_the_limit_from_either_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A source of exactly the limit launches, and a workspace file one byte or far over it is refused."""
    manager, _backend, _client = _manager(tmp_path, mode="local")
    context = _context(tmp_path, mode="local")
    workspace = agent_workspace_root_path(context.runtime_paths.storage_root, "watcher")
    workspace.mkdir(parents=True)
    (workspace / "watch.py").write_bytes(b"#" * (launch_contract.MAX_SOURCE_BYTES + 1))
    (workspace / "huge.py").write_bytes(b"#" * (2 * launch_contract.MAX_SOURCE_BYTES))
    _fake_local_supervisor(monkeypatch)

    for path in ("watch.py", "huge.py"):
        with pytest.raises(ScriptRunManagerError, match=f"exceeds the {launch_contract.MAX_SOURCE_BYTES}-byte limit"):
            await manager.run(context, path=path)
    run = await manager.run(context, source="#" * launch_contract.MAX_SOURCE_BYTES)

    assert run.state is ScriptRunState.RUNNING


@pytest.mark.asyncio
async def test_a_refused_local_launch_fails_its_start_and_ends_its_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A supervisor that refuses the run's handle fails the start, and the run ends instead of waiting on a process."""
    manager, _backend, _client = _manager(tmp_path, mode="local")

    async def refuse(*_args: object, **_kwargs: object) -> ShellRunResult:
        return ShellRunResult(message="Error: handle is already in use")

    _fake_local_supervisor(
        monkeypatch,
        launch=refuse,
        kill=SignalResult(outcome="unknown"),
        check=ProcessStatus(state="unknown"),
    )

    with pytest.raises(ScriptRunManagerError, match="handle is already in use"):
        await manager.run(_context(tmp_path, mode="local"), source="print('ok')\n")

    [stored] = manager.store.list_runs()
    assert stored.state is ScriptRunState.INTERRUPTED


@pytest.mark.asyncio
async def test_path_launch_materializes_private_workspace_template(tmp_path: Path) -> None:
    """Plain script path= launches materialize a fresh private workspace template before reading the file."""
    template_dir = tmp_path / "watcher_template"
    template_dir.mkdir()
    (template_dir / "check.py").write_text("print('ok')\n", encoding="utf-8")

    manager, _backend, _client = _manager(tmp_path)
    context = _context(tmp_path, private=True, template_dir=str(template_dir))
    run = await manager.run(context, path="check.py")

    assert run.state is ScriptRunState.RUNNING
