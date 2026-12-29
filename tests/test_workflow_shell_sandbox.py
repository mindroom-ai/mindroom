"""Tests for Phase 2 uniform K8s sandboxing of workflow.shell() and raw shell tool calls."""

from __future__ import annotations

import asyncio
import threading
from contextlib import contextmanager
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
import pytest_asyncio

from mindroom import workflow as sdk
from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.approval import manager as approval_manager
from mindroom.config.agent import AgentPrivateConfig
from mindroom.config.approval import ApprovalRuleConfig, ToolApprovalConfig
from mindroom.runtime_env_policy import KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY
from mindroom.script_runs.models import ScriptRunState
from mindroom.script_runs.reasons import WORKER_CONFIGURATION_CHANGED
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_system import sandbox_proxy
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.progress import report_tool_metadata
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.sandbox_proxy import WorkerStandIns, _resolve_named_shell_dispatch
from mindroom.tool_system.worker_routing import (
    build_agent_toolkit_worker_target,
    pinned_worker_kind,
    pinned_worker_state_scope_key,
    resolve_worker_key,
    shared_storage_root,
    visible_workspace_roots,
)
from mindroom.workers import named as named_module
from mindroom.workers.models import WorkerSandboxConfig
from mindroom.workers.named import named_worker_owner
from mindroom.workers.runtime import idle_worker_cleanup_owner
from mindroom.workflow_runs.graph import graph_rows
from mindroom.workflow_runs.models import WorkflowNodeState, WorkflowRunState
from mindroom.workflow_runs.replay import node_digest
from tests.fakes.scripted_model import answer, calls, tool_call
from tests.minimal_agent_fixtures import (  # noqa: F401 - agent_cli_api is a pytest fixture
    agent_cli_api,
    cli_window,
    install_scripted_shell,
    settled_receipt,
    shell_cli_owner,
)
from tests.scripted_agent_helpers import registered_toolkit
from tests.support.approvals import approval_manager_for_test
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.test_named_workers import _FakeBackend
from tests.workflow_helpers import NodeFailed, WorkflowStack, tool_args, workflow_stack

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator
    from pathlib import Path

    from mindroom.script_runs.broker import ScriptToolBroker, ScriptToolCallRequest
    from mindroom.script_runs.models import ScriptCallRecord
    from mindroom.workflow_runs.store import WorkflowRunStore, WorkflowRunWorker


@pytest_asyncio.fixture
async def stack(tmp_path: Path) -> AsyncIterator[WorkflowStack]:
    """Engine harness with one started run."""
    with workflow_stack(tmp_path) as harness:
        await harness.start()
        yield harness
        await harness.engine.close()


@contextmanager
def _k8s_shell_harness(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    *,
    named_workers: int = 4,
    backend_kind: str = "kubernetes",
    runtime_class_name: str | None = None,
    runtime_class_preserves_inodes: bool = False,
    scratch: bool = False,
    auxiliary: bool = False,
    proxy_handler: Callable[..., object] | None = None,
) -> Iterator[tuple[_FakeBackend, list[dict[str, Any]], Path]]:
    """Configure *stack* for K8s named/sandboxed shell proxy routing backed by _FakeBackend."""
    backend = _FakeBackend()
    requests: list[dict[str, Any]] = []
    env = {
        **stack.context.runtime_paths.process_env,
        "MINDROOM_WORKER_BACKEND": backend_kind,
        "MINDROOM_KUBERNETES_WORKER_RUNTIME_CLASS_PRESERVES_INODES": str(runtime_class_preserves_inodes),
        "MINDROOM_WORKER_CLEANUP_INTERVAL_SECONDS": "60",
        "MINDROOM_SANDBOX_PROXY_TOKEN": "test-token",
        "MINDROOM_SANDBOX_PROXY_URL": "http://127.0.0.1:8766",
    }
    if auxiliary:
        env |= {"MINDROOM_SCRATCH_WORKER_BACKEND": "kubernetes", "MINDROOM_SCRATCH_WORKER_AUTH_TOKEN": "test-scratch"}
    if scratch or auxiliary:
        env[KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY["scratch_url_template"]] = "https://{worker}.example.org"
    if runtime_class_name is not None:
        env[KUBERNETES_WORKER_BACKEND_CONFIG_ENV_BY_KEY["runtime_class_name"]] = runtime_class_name
    paths = replace(stack.context.runtime_paths, process_env=MappingProxyType(env))
    agent = stack.context.config.agents["watcher"]
    watcher = agent.model_copy(
        update={
            "worker_scope": "user_agent",
            "named_workers": named_workers,
            "worker_tools": [] if scratch or auxiliary else agent.worker_tools,
        },
    )
    cfg = stack.context.config.model_copy(update={"agents": {**stack.context.config.agents, "watcher": watcher}})
    if auxiliary:
        cfg.defaults.allow_shell_without_worker = True
    ctx = replace(stack.context, config=cfg, runtime_paths=paths)
    stack.context = stack.resolver.context = ctx
    stack.engine.runtime_paths = paths
    assert ctx.orchestrator is not None
    ctx.orchestrator.config = cfg

    root = shared_storage_root(paths.storage_root)
    owner_key = resolve_worker_key("user_agent", ctx.execution_identity, agent_name="watcher")
    assert owner_key is not None
    workspace = visible_workspace_roots(root, owner_key, cfg.get_agent_policies(), private_agent_names=frozenset())[0]
    (workspace / "repo").mkdir(parents=True, exist_ok=True)
    (workspace / "repo2").mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _lease(*_args: object, **_kwargs: object) -> Iterator[_FakeBackend]:
        yield backend

    def _fake_execute(**kwargs: object) -> object:
        req = kwargs["request"]
        requests.append({"request": req, "handle": kwargs["worker_handle"]})
        if proxy_handler is not None:
            return proxy_handler(req, kwargs["worker_handle"])
        report_tool_metadata(not_started=False, exit_code=0)
        return f"ran:{req.kwargs.get('args')}"

    monkeypatch.setattr("mindroom.tool_system.sandbox_proxy.lease_worker_manager", _lease)
    monkeypatch.setattr("mindroom.workers.named.lease_configured_primary_worker_manager", _lease)
    monkeypatch.setattr("mindroom.tool_system.sandbox_proxy.execute_worker_proxy_request", _fake_execute)
    if auxiliary:
        monkeypatch.setattr("mindroom.tool_system.sandbox_proxy.lease_primary_worker_manager", _lease)
    with idle_worker_cleanup_owner(auxiliary_scratch=auxiliary):
        yield backend, requests, workspace


async def _wait_retired(backend: _FakeBackend, expected: set[str]) -> None:
    deadline = asyncio.get_running_loop().time() + SETTLE_TIMEOUT_SECONDS
    while not expected.issubset(backend.retired):
        assert asyncio.get_running_loop().time() < deadline, f"Retired {backend.retired}, expected {expected}"
        await asyncio.sleep(0.02)


def _shell_call(cmd: str, **kwargs: object) -> dict[str, object]:
    return tool_args("shell", "run_shell_command", args=cmd, **kwargs)


def _persisted_lock(db: WorkflowRunStore, run_id: str, name: str) -> WorkflowRunWorker | None:
    return db.admit_run_worker(
        run_id,
        name,
        0,
        owner_scope="",
        workspace_root="",
        resource_profile=None,
        sandbox_json=None,
        commit=False,
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("agent_cli_api")
async def test_minimal_workflow_agent_uses_auxiliary_scratch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A workflow child with a local Bash can use its exact worker command through the CLI."""
    with (
        workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=()) as stack,
        _k8s_shell_harness(stack, monkeypatch, auxiliary=True, backend_kind="docker") as (backend, requests, _),
    ):
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        orchestrator = stack.context.orchestrator
        assert orchestrator is not None

        async def run_shell_command(args: str, kill_after: int = 120, tail: int = 100) -> str:  # noqa: ARG001
            owner = shell_cli_owner(orchestrator.agent_cli_registry)
            call_id = uuid4()
            await owner.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    toolkit="shell",
                    function="run_worker_command",
                    arguments={"worker": "build", "args": "true"},
                    call_id=call_id,
                ),
            )
            receipt = await settled_receipt(owner, str(call_id))
            assert receipt["status"] == "completed", receipt
            return str(receipt["outcome"])

        install_scripted_shell(monkeypatch, run_shell_command)
        model = stack.child_script(
            calls(tool_call("bash", "b1", command="mindroom-agent workers run build -- true")),
            answer("Done"),
        )
        try:
            assert await stack.result("@0", "agent", {"prompt": "Build", "minimal": True}) == "Done"
            assert len(requests) == 1, [m.content for m in model.requests[-1].messages if m.role == "tool"]
            [request] = requests
            assert request["request"].sandbox
            await _wait_retired(backend, {backend.specs[0].worker_key})
        finally:
            await stack.close()


@pytest.mark.asyncio
async def test_standard_workflow_agent_keeps_scratch_across_approval_pauses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A workflow agent's turn uses one worker until its job settles, even if policy rebuilds it."""
    with (
        workflow_stack(tmp_path, extra_tools=("workflow",), require_approval=()) as stack,
        _k8s_shell_harness(stack, monkeypatch, auxiliary=True, backend_kind="docker") as (backend, requests, _),
    ):
        stack.context.config.tool_approval.rules = [
            ApprovalRuleConfig(match="run_shell_command", action="require_approval", arguments={"args": "false"}),
        ]
        jobs = await stack.open_jobs()
        approvals = approval_manager_for_test(
            stack.context.runtime_paths,
            cards=jobs.journal.principal("router@shared"),
        )
        monkeypatch.setattr(approval_manager, "get_approval_store", lambda: approvals)
        stack.script_agents(monkeypatch)
        await stack.start()
        model = stack.child_script(
            calls(tool_call("run_worker_command", "first", worker="build", args="true")),
            calls(tool_call("run_worker_command", "second", worker="build", args="true")),
            answer("Done"),
        )
        try:
            assert await stack.result("@0", "agent", {"prompt": "Build"}) == "Done"
            assert not stack.resolver.asks
            assert len(requests) == 2, [
                message.content for message in model.requests[-1].messages if message.role == "tool"
            ]
            first, second = backend.specs
            assert first.worker_key == second.worker_key
            await _wait_retired(backend, {first.worker_key})
        finally:
            await approvals.shutdown()
            await stack.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("shell_allowlisted", [False, True])
@pytest.mark.parametrize("auxiliary", [False, True], ids=["exclusive", "auxiliary"])
async def test_named_shell_scratch_approval_survives_same_mode_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shell_allowlisted: bool,
    auxiliary: bool,
) -> None:
    """The saved sandbox and the broker's approval arguments agree even when the run worker is already locked."""
    with (
        workflow_stack(tmp_path) as stack,
        _k8s_shell_harness(
            stack,
            monkeypatch,
            scratch=not auxiliary,
            auxiliary=auxiliary,
            backend_kind="docker" if auxiliary else "kubernetes",
        ) as (backend, requests, _),
    ):
        if shell_allowlisted:
            stack.context.config.agents["watcher"].tools = [{"shell": {"include_tools": ["run_shell_command"]}}]
        stack.context.config.tool_approval = ToolApprovalConfig.model_validate(
            {
                "default": "auto_approve",
                "rules": [{"match": "run_shell_command", "arguments": {"sandbox": True}, "action": "require_approval"}],
            },
        )
        await stack.start()
        gate = stack.resolver.hold_approvals = asyncio.Event()
        try:
            await stack.submit("@0", "tool", tool_args(None, "run_shell_command", args="check", worker="box"))

            def failed_before_approval() -> bool:
                node = stack.store.get_node(stack.run_id, "@0")
                return node is not None and node.state == WorkflowNodeState.FAILED

            await stack.until(lambda: len(stack.resolver.asks) == 1 or failed_before_approval())
            assert stack.resolver.asks, stack.store.get_node(stack.run_id, "@0")
            locked = _persisted_lock(stack.store, stack.run_id, "box")
            assert locked is not None
            run = stack.store.get_run(stack.run_id)
            await stack.scripts.end(
                stack.attempt.run_id,
                ScriptRunState.INTERRUPTED,
                reason=WORKER_CONFIGURATION_CHANGED,
            )
            assert (await stack.engine.settle(run, replay=True)).state is WorkflowRunState.STARTING

            assert await stack.maintain() == [stack.run_id]
            retry = await stack.submit("@0", "tool", _shell_call("check", worker="box"))
            await stack.until(lambda: len(stack.resolver.asks) == 2 or requests)
            assert not requests
            gate.set()
            expected_result = {"output": "ran:check", "exit_code": 0}
            assert (await stack.settled(retry)).result == expected_result
            assert _persisted_lock(stack.store, stack.run_id, "box") == locked
            [spec] = backend.specs
            assert spec.sandbox == WorkerSandboxConfig()
            assert locked.owner_scope == resolve_worker_key("user_agent", stack.context.execution_identity)
            assert spec.state_scope_worker_key == pinned_worker_state_scope_key(spec.worker_key) == locked.owner_scope
            assert pinned_worker_kind(spec.worker_key) == "named"
            [exchange] = requests
            request, handle = exchange["request"], exchange["handle"]
            assert handle.worker_key == spec.worker_key
            assert request.worker_key == handle.runner_worker_key != spec.worker_key
            assert (request.sandbox, request.named_shell) == (True, "named")
            assert "worker" not in request.kwargs
            assert request.execution_identity is request.routing_agent_name is request.config_snapshot is None
            assert (request.base_dir, request.private_agent_names) == (None, [])
            await stack.finish_attempt(error="replay the completed call")
            await stack.resume(stack.run_id)
            replay = await stack.submit("@0", "tool", tool_args(None, "run_shell_command", args="check", worker="box"))
            assert (replay.cached, replay.result) == (True, expected_result)
            assert (len(stack.resolver.asks), len(requests)) == (2, 1)
        finally:
            gate.set()
            await stack.engine.close()


@pytest.mark.parametrize("background", [False, True])
def test_sdk_shell_forwarding_matches_direct_call(monkeypatch: pytest.MonkeyPatch, background: bool) -> None:
    """workflow.shell forwards the same arguments as a direct call and omits unset routing options."""
    captured: list[tuple[str, str, dict[str, object]]] = []

    def _fake_tool(toolkit: str, function: str, /, *, cached: bool = True, **arguments: object) -> dict[str, object]:
        del cached
        captured.append((toolkit, function, dict(arguments)))
        return {"exit_code": 0, "output": "ok"}

    monkeypatch.setattr(sdk, "tool", _fake_tool)
    monkeypatch.setattr(sdk, "_has_script_entry", lambda entry: background and entry == "script")
    assert sdk.shell("echo hi") == sdk.ShellResult(ok=True, exit_code=0, output="ok")
    arguments = captured[-1][2]
    assert arguments == {"args": "echo hi", "kill_after": 3600, "tail": 2000}
    assert node_digest("tool", _shell_call("echo hi", kill_after=3600, tail=2000)) == node_digest(
        "tool",
        {"toolkit": "shell", "function": "run_shell_command", "arguments": arguments},
    )

    sdk.shell(
        "pytest",
        timeout=90,
        worker="box",
        resource_profile="small",
        sandbox=False,
        mount_dir="repo",
        mount_read_only=True,
        workdir="src",
    )
    assert captured[-1] == (
        "shell",
        "run_shell_command" if background else "run_worker_command",
        {
            "args": "pytest",
            "kill_after": 90,
            "tail": 2000,
            "worker": "box",
            "resource_profile": "small",
            "sandbox": False,
            "mount_dir": "repo",
            "mount_read_only": True,
            "workdir": "src",
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("toolkit", ["shell", None], ids=["qualified", "bare"])
@pytest.mark.parametrize("service", [True, "true"])
async def test_workflow_shell_refuses_service_without_reserving_a_worker(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    toolkit: str | None,
    service: object,
) -> None:
    """Reject an impossible service call before it persists the named worker's settings."""
    with _k8s_shell_harness(stack, monkeypatch) as (_backend, requests, _workspace):
        with pytest.raises(NodeFailed) as error:
            await stack.result(
                "@0",
                "tool",
                tool_args(
                    toolkit,
                    "run_shell_command",
                    args="true",
                    service=service,
                    worker="box",
                    resource_profile="small",
                ),
            )
        assert _persisted_lock(stack.store, stack.run_id, "box") is None
        assert not requests
        message = "requires a managed top-level" if service is True else "service must be a boolean"
        assert message in str(error.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("service", [True, "true"])
@pytest.mark.parametrize(
    ("toolkit", "blocked"),
    [("shell", False), ("shell", True), (None, False), (None, True)],
    ids=["qualified", "blocked-qualified", "bare", "blocked-bare"],
)
async def test_workflow_shell_without_worker_options_refuses_service_before_quota(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    service: object,
    toolkit: str | None,
    blocked: bool,
) -> None:
    """A workflow shell request for a service must not enter the quota queue or dispatch."""
    if blocked:
        # Admission sees the candidate, but the broker's live surface excludes it.
        stack.resolver.context = replace(stack.context, tool_function_filter=lambda fn: fn.name != "run_shell_command")
    enter = AsyncMock(side_effect=AssertionError("Invalid service call entered quota"))
    monkeypatch.setattr(stack.engine, "enter", enter)
    with pytest.raises(NodeFailed) as error:
        await stack.result("@0", "tool", tool_args(toolkit, "run_shell_command", args="true", service=service))
    message = (
        "service=True requires a managed top-level run_shell_command call"
        if service is True
        else "service must be a boolean or null"
    )
    assert str(error.value) == ("Tool is unavailable" if blocked and toolkit is None else message)
    enter.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("worker", "message"),
    [(None, "unexpected keyword argument 'worker'"), (False, "worker must")],
)
async def test_raw_workflow_shell_worker_selector_does_not_fall_back(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    worker: object,
    message: str,
) -> None:
    """Raw tool calls forward even falsey selectors; unlike the typed shell SDK they do not discard them."""
    with _k8s_shell_harness(stack, monkeypatch) as (backend, requests, _workspace):
        with pytest.raises(NodeFailed, match=message):
            await stack.result("@0", "tool", tool_args("shell", "run_shell_command", args="true", worker=worker))
        assert not requests
        assert not backend.specs


@pytest.mark.asyncio
async def test_workflow_shell_ordinary_calls_do_not_need_an_early_proof(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plain bare shell commands leave live resolution to the dispatch broker."""
    proof = Mock(side_effect=AssertionError("Ordinary shell call built early"))
    monkeypatch.setattr(type(stack.broker), "workflow_shell_context", proof)
    for index, kwargs in enumerate(({}, {"service": None}, {"service": False})):
        request = tool_args(None, "run_shell_command", args="echo ready", **kwargs)
        assert await stack.result(f"@{index}", "tool", request) == {"exit_code": 0, "output": "ready"}
    proof.assert_not_called()


@pytest.mark.asyncio
async def test_workflow_shell_homonym_keeps_its_application_service_argument(stack: WorkflowStack) -> None:
    """The name alone does not reserve the service argument for the built-in shell."""

    class Parcel(Toolkit):
        def __init__(self) -> None:
            super().__init__(name="parcel", tools=[self.run_shell_command])

        def run_shell_command(self, *, service: str) -> str:
            return service

    with registered_toolkit("parcel", Parcel, function_names=("run_shell_command",)):
        stack.context.config.agents["watcher"].tools = ["parcel"]
        for index, toolkit in enumerate(("parcel", None)):
            request = tool_args(toolkit, "run_shell_command", service="express")
            assert await stack.result(f"@{index}", "tool", request) == "express"


@pytest.mark.asyncio
async def test_named_worker_reuse_inheritance_pure_output_conflict_and_retirement(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Named workers reuse one pod, inherit locked specs, omit headers, refuse conflicts/quota as FAILED, and retire."""
    with _k8s_shell_harness(
        stack,
        monkeypatch,
        named_workers=1,
        runtime_class_name="runc-overhead",
        runtime_class_preserves_inodes=True,
    ) as (backend, requests, workspace):
        r1 = await stack.result(
            "@0",
            "tool",
            _shell_call("setup", worker="box", sandbox=True, mount_dir="repo", resource_profile="small"),
        )
        assert r1 == {"output": "ran:setup", "exit_code": 0}
        assert not str(r1["output"]).startswith("[worker:")
        assert backend.specs[0].resource_profile == "small"
        assert backend.specs[0].sandbox == WorkerSandboxConfig(mount_dir="repo", mount_read_only=False)
        assert backend.specs[0].mirror_grantable_credentials is False
        assert requests[-1]["request"].sandbox is True

        # A workdir override on a follow-up does not change the locked mount or worker.
        r2 = await stack.result("@1", "tool", _shell_call("pytest", worker="box", workdir="."))
        assert r2 == {"output": "ran:pytest", "exit_code": 0}
        assert requests[-1]["request"].kwargs["workdir"] == "."
        assert requests[-1]["request"].base_dir == requests[0]["request"].base_dir
        assert backend.specs[-1].worker_key == backend.specs[0].worker_key
        assert backend.specs[-1].sandbox == WorkerSandboxConfig(mount_dir="repo", mount_read_only=False)
        assert backend.specs[-1].resource_profile == "small"

        # Conflicts & mindroom_output_path on flagless follow-up fail pre-dispatch with zero new pods.
        before = len(backend.specs)
        for idx, bad in enumerate(
            [
                {"worker": "box", "sandbox": False},
                {"worker": "box", "mount_dir": "repo2"},
                {"worker": "box", "mount_dir": "repo", "mount_read_only": True},
                {"worker": "box", "resource_profile": "large"},
                {"worker": "box", "mindroom_output_path": "out.txt"},
            ],
            start=2,
        ):
            with pytest.raises(NodeFailed) as exc_info:
                await stack.result(f"@{idx}", "tool", _shell_call("nope", **bad))
            node = stack.store.get_node(stack.run_id, f"@{idx}")
            assert exc_info.value.kind == "failed"
            assert node is not None
            assert (node.state, node.handle) == (WorkflowNodeState.FAILED, None)
        assert len(backend.specs) == before

        # Quota refusal inside sandbox_proxy sets not_started=True -> FAILED (never INDETERMINATE).
        with pytest.raises(NodeFailed) as exc_info:
            await stack.result("@7", "tool", _shell_call("over", worker="box2", sandbox=True))
        assert exc_info.value.kind == "failed"
        assert stack.store.get_node(stack.run_id, "@7").state is WorkflowNodeState.FAILED  # type: ignore[union-attr]

        # Deleted mount_dir on flagless follow-up fails pre-dispatch (mount_dir checked on effective lock).
        (workspace / "repo").rmdir()
        with pytest.raises(NodeFailed) as exc_info:
            await stack.result("@8", "tool", _shell_call("ls", worker="box"))
        assert exc_info.value.kind == "failed"
        assert len(backend.specs) == before

        worker_key = backend.specs[0].worker_key
        assert worker_key not in backend.retired
        await stack.engine.end_run(stack.store.get_run(stack.run_id), WorkflowRunState.COMPLETED, None)
        await _wait_retired(backend, {worker_key})


@pytest.mark.asyncio
@pytest.mark.parametrize("teardown", ["cancel", "close"])
async def test_named_worker_retires_on_cancel_and_engine_close(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    teardown: str,
) -> None:
    """Both engine.cancel() and engine.close() retire live run-scoped named worker pods."""
    with _k8s_shell_harness(stack, monkeypatch) as (backend, _requests, _workspace):
        await stack.result("@0", "tool", _shell_call("hi", worker="box", sandbox=True))
        worker_key = backend.specs[0].worker_key
        assert worker_key not in backend.retired
        if teardown == "cancel":
            await stack.engine.cancel(stack.run_id, reason="stop")
        else:
            await stack.engine.close()
        await _wait_retired(backend, {worker_key})


@pytest.mark.asyncio
async def test_restart_resume_persisted_worker_lock_order_independence_and_tamper_guards(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persisted workflow_run_workers prevents silent downgrade on resume, ignores seq order, and fails closed on tamper."""
    first_call = _shell_call(
        "init",
        worker="box",
        sandbox=True,
        mount_dir="repo",
        mount_read_only=True,
        resource_profile="small",
    )
    with _k8s_shell_harness(stack, monkeypatch) as (backend1, requests1, _workspace):
        await stack.result("@0", "tool", first_call)
        assert _persisted_lock(stack.store, stack.run_id, "unrelated") is None
        lock = _persisted_lock(stack.store, stack.run_id, "box")
        assert lock is not None
        assert lock.workspace_root == "agents/watcher/workspace"
        assert (lock.resource_profile, lock.sandbox_json) == ("small", '{"mount_dir":"repo","mount_read_only":true}')
        assert requests1[-1]["request"].sandbox is True

        await stack.engine.end_run(stack.store.get_run(stack.run_id), WorkflowRunState.INTERRUPTED, "restart")
        await _wait_retired(backend1, {backend1.specs[0].worker_key})
        assert not named_module._fleets

    await stack.restart()
    with _k8s_shell_harness(stack, monkeypatch) as (backend2, requests2, _workspace):
        await stack.resume(stack.run_id)
        assert (await stack.submit("@0", "tool", first_call)).cached is True
        assert backend2.specs == []

        # Flagless follow-up after restart MUST inherit persisted sandbox + resource_profile (never downgrade!).
        assert await stack.result("@1", "tool", _shell_call("check", worker="box")) == {
            "output": "ran:check",
            "exit_code": 0,
        }
        assert backend2.specs[0].sandbox == WorkerSandboxConfig(mount_dir="repo", mount_read_only=True)
        assert backend2.specs[0].resource_profile == "small"
        assert backend2.specs[0].mirror_grantable_credentials is False
        assert requests2[-1]["request"].sandbox is True

        # Swap seqs (flagless @1 -> seq=1, sandboxed @0 -> seq=2): immutable lock still governs (no seq-scan bug!).
        with stack.store.write_transaction() as conn:
            conn.execute("UPDATE workflow_nodes SET seq = 99 WHERE run_id = ? AND key = '@0'", (stack.run_id,))
            conn.execute("UPDATE workflow_nodes SET seq = 1 WHERE run_id = ? AND key = '@1'", (stack.run_id,))
            conn.execute("UPDATE workflow_nodes SET seq = 2 WHERE run_id = ? AND key = '@0'", (stack.run_id,))
        assert await stack.result("@2", "tool", _shell_call("order", worker="box")) == {
            "output": "ran:order",
            "exit_code": 0,
        }
        assert backend2.specs[-1].sandbox == WorkerSandboxConfig(mount_dir="repo", mount_read_only=True)

        # Parallel foreach-style calls to the same named worker remain order-independent and enforce the lock.
        par_ok = await asyncio.gather(
            stack.result("/0:a@0", "tool", _shell_call("par-a", worker="box")),
            stack.result(
                "/0:b@0",
                "tool",
                _shell_call("par-b", worker="box", sandbox=True, mount_dir="repo", mount_read_only=True),
            ),
        )
        assert par_ok == [
            {"output": "ran:par-a", "exit_code": 0},
            {"output": "ran:par-b", "exit_code": 0},
        ]
        assert all(
            spec.sandbox == WorkerSandboxConfig(mount_dir="repo", mount_read_only=True) for spec in backend2.specs
        )

        # Persisted lock corruption & owner_scope tamper guards all fail closed before dispatch with zero extra pods.
        before = len(backend2.specs)
        for idx, sql in enumerate(
            [
                (
                    "UPDATE workflow_run_workers SET owner_scope = 'v1:other:user_agent:bob:watcher' "
                    "WHERE run_id = ? AND worker_name = 'box'",
                    (stack.run_id,),
                ),
                (
                    "UPDATE workflow_run_workers SET owner_scope = ?, sandbox_json = '{bad' "
                    "WHERE run_id = ? AND worker_name = 'box'",
                    (lock.owner_scope, stack.run_id),
                ),
                (
                    "UPDATE workflow_run_workers SET sandbox_json = ?, resource_profile = 'huge' "
                    "WHERE run_id = ? AND worker_name = 'box'",
                    (lock.sandbox_json, stack.run_id),
                ),
            ],
            start=3,
        ):
            with stack.store.write_transaction() as conn:
                conn.execute(*sql)
            with pytest.raises(NodeFailed) as exc_info:
                await stack.result(f"@{idx}", "tool", _shell_call("x", worker="box"))
            assert exc_info.value.kind == "failed"
        with stack.store.write_transaction() as conn:
            conn.execute(
                "UPDATE workflow_run_workers SET workspace_root = '', resource_profile = ? "
                "WHERE run_id = ? AND worker_name = 'box'",
                (lock.resource_profile, stack.run_id),
            )
        with pytest.raises(NodeFailed, match="different workspace"):
            await stack.result("@6", "tool", _shell_call("x", worker="box"))
        assert len(backend2.specs) == before

        # Verify store.prune() cascades deletion of workflow_run_workers via ON DELETE CASCADE.
        await stack.engine.end_run(stack.store.get_run(stack.run_id), WorkflowRunState.COMPLETED, None)
        assert stack.store.prune("2999-01-01T00:00:00Z") == 1
        assert _persisted_lock(stack.store, stack.run_id, "box") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("new_private_root", [None, "moved"], ids=["shared", "different-private-root"])
async def test_resumed_named_worker_refuses_workspace_change(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    new_private_root: str | None,
) -> None:
    """A flagless follow-up must refuse a different workspace even when both mount targets exist."""

    def use_private_workspace(private: AgentPrivateConfig) -> None:
        ctx = stack.context
        watcher = ctx.config.agents["watcher"].model_copy(update={"worker_scope": None, "private": private})
        cfg = ctx.config.model_copy(update={"agents": {**ctx.config.agents, "watcher": watcher}})
        stack.context = stack.resolver.context = replace(ctx, config=cfg)
        root = shared_storage_root(ctx.runtime_paths.storage_root)
        key = resolve_worker_key("user_agent", ctx.execution_identity, agent_name="watcher")
        assert key is not None
        (workspace,) = visible_workspace_roots(
            root,
            key,
            cfg.get_agent_policies(),
            private_agent_names=frozenset({"watcher"}),
        )
        (workspace / "repo").mkdir(parents=True, exist_ok=True)

    with _k8s_shell_harness(stack, monkeypatch) as (backend, _, _):
        use_private_workspace(AgentPrivateConfig(per="user_agent"))
        await stack.result("@0", "tool", _shell_call("init", worker="box", mount_dir="repo"))
        await stack.engine.end_run(stack.store.get_run(stack.run_id), WorkflowRunState.INTERRUPTED, "restart")
        await _wait_retired(backend, {backend.specs[0].worker_key})

    await stack.restart()
    with _k8s_shell_harness(stack, monkeypatch) as (backend, requests, _):
        if new_private_root is not None:
            use_private_workspace(AgentPrivateConfig(per="user_agent", root=new_private_root))
        await stack.resume(stack.run_id)
        with pytest.raises(NodeFailed, match="different workspace"):
            await stack.result("@1", "tool", _shell_call("check", worker="box"))
        assert backend.specs == requests == []


@pytest.mark.asyncio
async def test_unnamed_sandbox_call_scoped_parallel_isolation_and_immediate_retirement(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unnamed sandboxed calls synthesize per-call wf-* pods, never collide in parallel, and retire immediately."""
    with _k8s_shell_harness(stack, monkeypatch) as (backend, requests, _workspace):
        r_a, r_b = await asyncio.gather(
            stack.result("/0:a@0", "tool", _shell_call("job-a", sandbox=True, resource_profile="small")),
            stack.result(
                "/0:b@0",
                "tool",
                _shell_call("job-b", mount_dir="repo", mount_read_only=True, resource_profile="large"),
            ),
        )
        assert (r_a["exit_code"], str(r_a["output"]).startswith("[worker:")) == (0, False)
        assert (r_b["exit_code"], str(r_b["output"]).startswith("[worker:")) == (0, False)
        assert len(backend.specs) == 2
        assert backend.specs[0].worker_key != backend.specs[1].worker_key
        assert {req["request"].kwargs["args"] for req in requests} == {"job-a", "job-b"}
        assert {req["request"].named_shell for req in requests} == {"named", "read_only"}
        assert all("worker" not in req["request"].kwargs for req in requests)

        # Synthetic worker name is NOT persisted in node.request or workflow_run_workers.
        assert "worker" not in stack.store.get_node(stack.run_id, "/0:a@0").request["arguments"]  # type: ignore[union-attr,index]
        assert "worker" not in stack.store.get_node(stack.run_id, "/0:b@0").request["arguments"]  # type: ignore[union-attr,index]
        with stack.store.write_transaction() as conn:
            assert not conn.execute(
                "SELECT 1 FROM workflow_run_workers WHERE run_id = ?",
                (stack.run_id,),
            ).fetchall()

        # Both ephemeral pods retire immediately while the run is still RUNNING.
        assert stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING
        await _wait_retired(backend, {spec.worker_key for spec in backend.specs})


@pytest.mark.asyncio
@pytest.mark.parametrize("toolkit", ["shell", None], ids=["qualified", "bare"])
async def test_broker_resource_ref_fences_in_flight_call_on_run_end(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    toolkit: str | None,
) -> None:
    """Ending a run while a shielded broker call is in-flight defers pod retirement until that call settles."""
    entered, release = threading.Event(), threading.Event()

    def _blocking_proxy(_req: object, _handle: object) -> str:
        entered.set()
        assert release.wait(SETTLE_TIMEOUT_SECONDS)
        report_tool_metadata(not_started=False, exit_code=0)
        return "finished"

    with _k8s_shell_harness(stack, monkeypatch, proxy_handler=_blocking_proxy) as (backend, _requests, _workspace):
        try:
            request = tool_args(toolkit, "run_shell_command", args="slow", worker="box", sandbox=True)
            await stack.submit("@0", "tool", request)
            assert await asyncio.to_thread(entered.wait, SETTLE_TIMEOUT_SECONDS)
            worker_key = backend.specs[0].worker_key

            ended = await stack.engine.end_run(stack.store.get_run(stack.run_id), WorkflowRunState.CANCELLED, "stop")
            assert ended.state is WorkflowRunState.CANCELLED
            # Fleet ownership is cleared synchronously at the last release, before asynchronous pod retirement.
            assert (f"workflow:{stack.run_id}", False) in named_module._fleets
            assert worker_key not in backend.retired
        finally:
            release.set()
        await _wait_retired(backend, {worker_key})


@pytest.mark.asyncio
async def test_bare_shell_reserves_named_worker_before_broker_claim(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A later qualified call omitting options inherits the first call's lock even while that call waits at the broker."""
    pending, release = asyncio.Event(), asyncio.Event()
    broker_cls = type(stack.broker)
    execute = broker_cls._execute_trusted_call

    async def _pause_first_claim(broker: ScriptToolBroker, request: ScriptToolCallRequest) -> ScriptCallRecord:
        if request.arguments["args"] == "first":
            pending.set()
            await release.wait()
        return await execute(broker, request)

    monkeypatch.setattr(broker_cls, "_execute_trusted_call", _pause_first_claim)
    with _k8s_shell_harness(stack, monkeypatch) as (backend, requests, _workspace):
        try:
            options = {"worker": "box", "mount_dir": "repo", "resource_profile": "small"}
            first = await stack.submit("@0", "tool", tool_args(None, "run_shell_command", args="first", **options))
            await asyncio.wait_for(pending.wait(), SETTLE_TIMEOUT_SECONDS)
            assert backend.specs == requests == []
            lock = _persisted_lock(stack.store, stack.run_id, "box")
            assert lock is not None
            assert (lock.resource_profile, lock.sandbox_json) == (
                "small",
                '{"mount_dir":"repo","mount_read_only":false}',
            )

            assert await stack.result("@1", "tool", _shell_call("second", worker="box")) == {
                "output": "ran:second",
                "exit_code": 0,
            }
            [spec] = backend.specs
            assert (spec.resource_profile, spec.sandbox) == ("small", WorkerSandboxConfig(mount_dir="repo"))
        finally:
            release.set()
        assert (await stack.settled(first)).result == {"output": "ran:first", "exit_code": 0}
        assert [request["handle"].worker_key for request in requests] == [spec.worker_key, spec.worker_key]


@pytest.mark.asyncio
async def test_bare_shell_refuses_mismatched_worker_authority_before_dispatch(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exposed shell function alone does not give the attempt authority to lock or dispatch a worker."""
    resolve = stack.resolver.resolve_worker_authority
    monkeypatch.setattr(
        stack.resolver,
        "resolve_worker_authority",
        lambda run, *, context: replace(resolve(run, context=context), worker_id="different-worker"),
    )
    plan = Mock(wraps=stack.store.admit_run_worker)
    monkeypatch.setattr(type(stack.store), "admit_run_worker", plan)
    with _k8s_shell_harness(stack, monkeypatch) as (backend, requests, _workspace):
        with pytest.raises(NodeFailed, match=r"^Tool is unavailable$"):
            await stack.result("@0", "tool", tool_args(None, "run_shell_command", args="blocked", worker="box"))
        plan.assert_not_called()
        node = stack.store.get_node(stack.run_id, "@0")
        assert node is not None
        assert node.handle is None
        assert _persisted_lock(stack.store, stack.run_id, "box") is None
        assert backend.specs == requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kwargs", "harness_opts", "expected_msg"),
    [
        ({"sandbox": False, "mount_dir": "repo"}, {}, "mount_dir always runs in sandbox mode"),
        ({"mount_read_only": True}, {}, "mount_read_only requires mount_dir"),
        ({"resource_profile": "large"}, {}, "resource_profile requires worker"),
        ({"worker": "box"}, {"named_workers": 0}, "Named workers are off"),
        ({"sandbox": True}, {"backend_kind": "docker"}, "kubernetes worker backend"),
        ({"mount_dir": "repo"}, {"runtime_class_name": "gvisor"}, "runtimeClassName"),
        ({"worker": "BAD_NAME"}, {}, "worker must be 1 to 32"),
        ({"mount_dir": "does-not-exist"}, {}, "does not exist"),
    ],
)
async def test_pre_dispatch_refusals_settle_failed_with_zero_pods(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    kwargs: dict[str, object],
    harness_opts: dict[str, Any],
    expected_msg: str,
) -> None:
    """Invalid options, disabled named_workers, non-K8s, runtimeClassName+mount_dir, and missing dirs settle FAILED."""
    with _k8s_shell_harness(stack, monkeypatch, **harness_opts) as (backend, _requests, _workspace):
        with pytest.raises(NodeFailed) as exc_info:
            await stack.result("@0", "tool", _shell_call("echo hi", **kwargs))
        node = stack.store.get_node(stack.run_id, "@0")
        assert exc_info.value.kind == "failed"
        assert expected_msg in str(exc_info.value)
        assert node is not None
        assert (node.state, node.handle) == (WorkflowNodeState.FAILED, None)
        assert backend.specs == []


@pytest.mark.asyncio
async def test_malformed_sandbox_shell_arguments_fail_before_worker_routing(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A misspelled shell argument must not send sandboxed work to an ordinary worker."""
    with _k8s_shell_harness(stack, monkeypatch) as (backend, requests, _workspace):
        with pytest.raises(NodeFailed, match="Invalid shell arguments") as exc_info:
            await stack.result("@0", "tool", tool_args("shell", "run_shell_command", cmd="echo hi", sandbox=True))
        assert exc_info.value.kind == "failed"
        assert backend.specs == requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("lost_response", [False, True])
async def test_dispatched_sandboxed_shell_shows_worker_wait(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    lost_response: bool,
) -> None:
    """The running node shows its sandbox, and both terminal outcomes keep the worker wait out of the result."""
    ticks = iter([0.0, 1.25, 2.0, 4.0])
    monkeypatch.setattr(sandbox_proxy, "monotonic", lambda: next(ticks), raising=False)
    running_links: list[dict[str, str]] = []

    def _proxy(_req: object, _handle: object) -> str:
        node = stack.store.get_node(stack.run_id, "@0")
        assert node is not None
        assert node.state is WorkflowNodeState.RUNNING
        running_links.append(node.links)
        report_tool_metadata(not_started=False)
        if lost_response:
            msg = "connection dropped after dispatch"
            raise RuntimeError(msg)
        report_tool_metadata(exit_code=0)
        return "sample"

    with _k8s_shell_harness(stack, monkeypatch, proxy_handler=_proxy) as (backend, _requests, _workspace):
        args = _shell_call("echo sample", mount_dir="repo")
        result = await stack.settled(await stack.submit("@0", "tool", args))
        if lost_response:
            assert result.state is WorkflowNodeState.INDETERMINATE
        else:
            assert (result.state, result.result) == (WorkflowNodeState.COMPLETED, {"output": "sample", "exit_code": 0})
        node = stack.store.get_node(stack.run_id, "@0")
        assert node is not None
        assert running_links == [{"sandbox": "true"}]
        assert node.links == {"sandbox": "true", "worker_wait_ms": "1250"}
        assert node.handle is not None
        script_id, _, call_id = node.handle.ref.partition(":")
        facts = stack.script_store.get_call(script_id, call_id).metadata or {}
        assert (facts.get("sandbox"), facts.get("worker_wait_ms")) == (True, 1250)
        row = graph_rows([node], {}, [], []).nodes[0]
        assert (row["sandbox"], row["worker_wait_ms"], node.digest) == (True, 1250, node_digest("tool", args))
        assert len(backend.specs) == 1
        await _wait_retired(backend, {backend.specs[0].worker_key})

        if not lost_response:
            follower = tool_args("counter", "count")
            await stack.result("@1", "tool", follower)
            await stack.end_attempt(ScriptRunState.FAILED)
            await stack.resume(stack.run_id)
            assert await stack.result("@0", "tool", args, {"cached": False}) == result.result
            replayed = stack.store.get_node(stack.run_id, "@0")
            assert replayed is not None
            assert replayed.links["worker_wait_ms"] == "2000"
            assert (await stack.submit("@1", "tool", follower)).cached


@pytest.mark.asyncio
async def test_named_worker_owner_takes_precedence_over_ambient_turn_id(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit named_worker_owner() beats ambient context.turn_id and exposes prelocked sandbox to locked_sandbox()."""
    with _k8s_shell_harness(stack, monkeypatch):
        ambient_ctx = replace(stack.context, turn_id="ambient-turn-id")
        target = build_agent_toolkit_worker_target(
            "user_agent",
            "watcher",
            is_private=False,
            execution_identity=ambient_ctx.execution_identity,
            runtime_paths=ambient_ctx.runtime_paths,
        )
        stand_ins = WorkerStandIns(
            tool_name="shell",
            runtime_paths=ambient_ctx.runtime_paths,
            credentials_manager=None,
            tools=ambient_ctx.plugins.tools,
            worker_target=target,
            runtime_config=ambient_ctx.config,
        )
        locked = WorkerSandboxConfig(mount_dir="repo", mount_read_only=True)
        async with execution_resources(response=True, jobs_enabled=False):
            with (
                tool_runtime_context(ambient_ctx),
                named_worker_owner(
                    "workflow:explicit-owner",
                    prelocked={"box": ("small", locked)},
                ),
            ):
                _, call = _resolve_named_shell_dispatch(
                    stand_ins,
                    {"worker": "box", "args": "echo hi"},
                    isolated=False,
                )
                assert call is not None
                assert call._fleet.owner_id == "workflow:explicit-owner"
                assert call.locked_sandbox(target.worker_key) == locked


@pytest.mark.asyncio
async def test_interrupted_workflow_run_replay_preserves_pods_until_terminal_settlement(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay to STARTING preserves worker pods and _RunState; terminal INTERRUPTED releases pods and evicts _RunState."""
    with _k8s_shell_harness(stack, monkeypatch) as (backend, _requests, _workspace):
        assert await stack.result("@0", "tool", _shell_call("step1", worker="box", sandbox=True)) == {
            "output": "ran:step1",
            "exit_code": 0,
        }
        assert len(backend.specs) == 1
        worker_key = backend.specs[0].worker_key
        assert stack.run_id in stack.engine._runs

        # Attempt replay (STARTING) must keep run-scoped worker resources alive.
        run = stack.store.get_run(stack.run_id)
        replayed = await stack.engine.end_run(run, WorkflowRunState.STARTING, None, finished_at=None)
        assert replayed.state is WorkflowRunState.STARTING
        assert worker_key not in backend.retired
        assert named_module._fleets
        assert stack.run_id in stack.engine._runs

        # Terminal INTERRUPTED settlement releases worker pods, clears fleets, and evicts _RunState.
        ended = await stack.engine.end_run(replayed, WorkflowRunState.INTERRUPTED, "interrupted")
        assert ended.state is WorkflowRunState.INTERRUPTED
        await _wait_retired(backend, {worker_key})
        assert not named_module._fleets
        assert stack.run_id not in stack.engine._runs


@pytest.mark.asyncio
async def test_unhashable_resource_profile_fails_as_refused_node(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-string/unhashable resource_profile (list/dict) in raw workflow.tool fails cleanly without TypeError."""
    with _k8s_shell_harness(stack, monkeypatch) as (backend, _requests, _workspace):
        for index, bad_profile in enumerate((["large"], {"size": "large"})):
            with pytest.raises(NodeFailed) as exc_info:
                await stack.result(
                    f"@{index}",
                    "tool",
                    {
                        "toolkit": "shell",
                        "function": "run_shell_command",
                        "arguments": {"args": "echo hi", "worker": "box", "resource_profile": bad_profile},
                    },
                )
            assert exc_info.value.kind == "failed"
            assert "resource_profile must be small, standard, or large." in str(exc_info.value)
        assert backend.specs == []
