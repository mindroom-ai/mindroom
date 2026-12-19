"""A trusted Docker reply can name an isolated Kubernetes shell without moving its normal tools."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import httpx
import pytest

from mindroom.agent_cli.minimal_agent import minimal_turn
from mindroom.approval.placement import approval_arguments, approval_tool_digest
from mindroom.config.worker_backend import WorkerBackendError, scratch_workers_enabled
from mindroom.llm.messages import system_text
from mindroom.tool_jobs.instances import background_runtime_scope
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_system import sandbox_proxy
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.toolkits import toolkit_function
from mindroom.workers import named
from mindroom.workers.runtime import idle_worker_cleanup_owner, lease_primary_worker_manager
from tests.auxiliary_shell_helpers import (  # noqa: F401 - pytest fixtures
    _shell,
    aux_config,
    aux_paths,
    aux_reply,
    build_agent,
    route_scratch,
)
from tests.fakes.scripted_model import ScriptedModel, answer, calls, tool_call
from tests.identity_helpers import persist_entity_accounts
from tests.test_named_workers import _FakeBackend, _retired
from tests.test_sandbox_proxy import (
    _offered_entrypoint,
)
from tests.tool_job_helpers import call_job_tool, job_actor, run_job_turn, tool_job_runtime, toolkit_job_tools

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.runtime_context import ToolRuntimeContext


@pytest.mark.parametrize(
    "override",
    [
        {"MINDROOM_SCRATCH_WORKER_BACKEND": "docker"},
        {"MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": ""},
        {"MINDROOM_KUBERNETES_SCRATCH_WORKER_URL_TEMPLATE": "http://{worker}.scratch.example.org"},
        {"MINDROOM_SCRATCH_WORKER_AUTH_TOKEN": ""},
        {"MINDROOM_SCRATCH_WORKER_AUTH_TOKEN": "test-docker"},
        {"MINDROOM_SANDBOX_PROXY_TOKEN": ""},
        {"MINDROOM_KUBERNETES_WORKER_ENABLE_SERVICE_LINKS": "true"},
    ],
)
def test_unsafe_auxiliary_config_cannot_lease_any_backend(paths: RuntimePaths, override: dict[str, str]) -> None:
    """Partial or unsafe opt-in cannot build even an ordinary Kubernetes or Docker backend for a named call."""
    settings = {**paths.process_env, "MINDROOM_KUBERNETES_WORKER_IMAGE": "runner:test", **override}
    paths = replace(paths, process_env=settings)
    assert not scratch_workers_enabled(paths)
    with pytest.raises(WorkerBackendError):
        lease_primary_worker_manager(paths, proxy_url=None, proxy_token=None, auxiliary_scratch=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("overrides", "workflow_owner"),
    [
        ({"_matrix_reply_available": False}, False),
        ({"_interactive_reply_requester_id": None}, False),
        ({"_delegated_child": True}, False),
        ({"_matrix_reply_available": False, "_delegated_child": False}, False),  # workflow self-copy
        ({"automation_origin": "scheduled"}, False),
        ({"requester_id": "@someone-else:example.org"}, False),
        ({}, True),
        (None, False),  # detached; the retained toolkit still has its original requester and agent
    ],
)
async def test_retained_shell_refuses_named_dispatch_without_the_reply_capability(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, object] | None,
    workflow_owner: bool,
) -> None:
    """A retained function cannot start scratch from a synthetic, delegated, automated, or detached call."""
    lease = Mock(side_effect=AssertionError("no worker manager should be leased"))
    monkeypatch.setattr(sandbox_proxy, "lease_primary_worker_manager", lease)
    context = None if overrides is None else replace(reply, **overrides)
    with idle_worker_cleanup_owner(auxiliary_scratch=True), tool_runtime_context(reply):
        run = _offered_entrypoint(_shell(paths, config), "run_shell_command")
        async with execution_resources(response=True):
            with (
                tool_runtime_context(context),
                named.named_worker_owner("workflow-synthetic-shell") if workflow_owner else nullcontext(),
            ):
                with pytest.raises(named.NamedWorkerError, match="live top-level interactive reply"):
                    await run(args="printf wrong", worker="backend")
                offered = toolkit_function(_shell(paths, config), "run_shell_command")
                assert offered is not None
                assert "worker" not in offered.parameters["properties"]
    lease.assert_not_called()


@pytest.mark.asyncio
async def test_auxiliary_shell_invalid_options_and_unavailable_backend_never_run_locally(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Named intent survives bad selectors and cluster failures instead of reaching the local shell."""
    lease = Mock(side_effect=WorkerBackendError("cluster unavailable"))
    monkeypatch.setattr(sandbox_proxy, "lease_primary_worker_manager", lease)
    with idle_worker_cleanup_owner(auxiliary_scratch=True), tool_runtime_context(reply):
        async with execution_resources(response=True):
            run = _offered_entrypoint(_shell(paths, config), "run_shell_command")
            mark = tmp_path / "never-written"
            command = f"touch {mark}"
            for kwargs in (
                {"worker": "bad/path"},
                {"worker": False},
                {"worker": "backend", "sandbox": False},
                {"worker": "backend", "mount_dir": "repo"},
                {"worker": "backend", "mount_read_only": True},
                {"worker": "backend", "resource_profile": "unbounded"},
                {"worker": None, "resource_profile": "large"},
            ):
                with pytest.raises(named.NamedWorkerError):
                    await run(args=command, **kwargs)
            lease.assert_not_called()
            runtime = await tool_job_runtime(paths.storage_root)
            try:
                actor = job_actor(
                    *toolkit_job_tools(_shell(paths, config), authored_name="shell").values(),
                    name="code",
                )
                with background_runtime_scope(paths, runtime):
                    failed = await call_job_tool(actor, "run_shell_command", {"args": command, "worker": "backend"})
                assert failed.is_error
                assert "cluster unavailable" in failed.content
            finally:
                await runtime.shutdown()
            assert not mark.exists()
            assert await run(args="printf still-local", worker=None) == "still-local"


def test_auxiliary_shell_approval_is_distinct_from_exclusive_and_ordinary_placement(paths: RuntimePaths) -> None:
    """Approvals bind this lane only for fresh named shell placement, never for delegates or the usual shell."""
    primary = replace(paths, process_env={**paths.process_env, "MINDROOM_SCRATCH_WORKER_BACKEND": ""})
    exclusive = replace(paths, process_env={**paths.process_env, "MINDROOM_WORKER_BACKEND": "kubernetes"})
    named_call = {"worker": "backend", "resource_profile": "large"}
    assert len({approval_tool_digest("run_shell_command", named_call, p) for p in (paths, primary, exclusive)}) == 3
    assert approval_arguments("run_shell_command", named_call, paths) == {**named_call, "sandbox": True}
    for function, arguments in (
        ("run_shell_command", {"worker": None}),
        ("run_subagent", {"agent": "code", "dedicated_worker": True}),
    ):
        assert approval_tool_digest(function, arguments, paths) == approval_tool_digest(function, arguments, primary)
        assert approval_arguments(function, arguments, paths) == arguments


@pytest.mark.parametrize("deferred", [False, True])
def test_minimal_reply_discovers_auxiliary_shell_without_switching_workspace(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    deferred: bool,
) -> None:
    """Minimal Bash advertises worker placement through the CLI even when its shell is deferred."""
    if deferred:
        config.agents["code"].tools = [{"shell": {"defer": True}}]
    persist_entity_accounts(config, paths)
    with idle_worker_cleanup_owner(auxiliary_scratch=True), tool_runtime_context(reply):
        build = build_agent(paths, config, reply, minimal=True)
    turn = minimal_turn(
        build,
        session_preamble="",
        transient_memory="",
        system_enrichment=(),
        transient_enrichment=(),
    )
    prompt = system_text(turn.system_messages)
    assert "mindroom-agent workers run NAME -- COMMAND" in prompt
    assert "ordinary Bash commands stay local" in prompt


@pytest.mark.asyncio
async def test_auxiliary_shell_refuses_service_before_job_admission(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A service request is rejected before it can lose the reserved service argument on its way to the proxy."""
    lease = Mock(side_effect=AssertionError("no worker manager should be leased"))
    monkeypatch.setattr(sandbox_proxy, "lease_primary_worker_manager", lease)
    runtime = await tool_job_runtime(paths.storage_root)
    try:
        with (
            idle_worker_cleanup_owner(auxiliary_scratch=True),
            tool_runtime_context(reply),
            background_runtime_scope(paths, runtime),
        ):
            shell = _shell(paths, config)
            actor = job_actor(*toolkit_job_tools(shell, authored_name="shell").values(), name="code")
            model = ScriptedModel(
                [
                    calls(tool_call("run_shell_command", "named", args="true", worker="backend", service=True)),
                    answer("done"),
                ],
            )
            async with execution_resources(response=True):
                record = await run_job_turn(actor, model)
        [refused] = record.tools
        assert refused.is_error
        assert "only supported for local shell calls" in str(refused.result)
        assert not await runtime.list_jobs(owner=reply.execution_identity, depth=0)
        lease.assert_not_called()
    finally:
        await runtime.shutdown()


@pytest.mark.asyncio
async def test_auxiliary_admission_rechecks_live_placement_after_worker_start(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grant withdrawn while the cluster is provisioning cannot send the command to the ready runner."""
    backend = _FakeBackend()
    client = Mock(side_effect=AssertionError("revoked call reached the runner"))
    live = config

    def revoke() -> None:
        nonlocal live
        live = config.model_copy(deep=True)
        live.agents["code"].named_workers = 0

    route_scratch(monkeypatch, backend)
    monkeypatch.setattr(httpx, "Client", client)
    backend.after_listing = revoke
    runtime = await tool_job_runtime(paths.storage_root)
    try:
        with (
            idle_worker_cleanup_owner(auxiliary_scratch=True),
            tool_runtime_context(replace(reply, config_provider=lambda: live)),
        ):
            shell = _shell(paths, config)
            actor = job_actor(*toolkit_job_tools(shell, authored_name="shell").values(), name="code")
            async with execution_resources(response=True, jobs_enabled=False):
                with background_runtime_scope(paths, runtime):
                    result = await call_job_tool(
                        actor,
                        "run_shell_command",
                        {"args": "printf never", "worker": "backend"},
                    )
                assert result.is_error
                assert "Named workers are off" in result.content
                live.agents["code"].named_workers = 2
                live.agents["code"].worker_tools = ["shell"]
                retained = _offered_entrypoint(shell, "run_shell_command")
                with pytest.raises(named.NamedWorkerError, match="require explicit local placement"):
                    await retained(args="printf never", worker="backend")
    finally:
        await runtime.shutdown()
    [started] = backend.specs
    assert await _retired(backend) == [started.worker_key]
    client.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable", ["auth", "cleanup", "non-interactive"])
async def test_unavailable_auxiliary_selectors_do_not_become_local_commands(
    paths: RuntimePaths,
    config: Config,
    reply: ToolRuntimeContext,
    tmp_path: Path,
    unavailable: str,
) -> None:
    """The native JSON parser must not turn explicit placement intent into a primary shell call."""
    if unavailable == "auth":
        paths = replace(paths, process_env={**paths.process_env, "MINDROOM_SCRATCH_WORKER_AUTH_TOKEN": ""})
        reply = replace(reply, runtime_paths=paths)
    if unavailable == "non-interactive":
        reply = replace(reply, _interactive_reply_requester_id=None)
    mark = tmp_path / "refused"
    selectors = [
        *({"worker": value} for value in ("backend", "null", "none", " Null ", False)),
        {"resource_profile": "null"},
        {"mount_dir": "none"},
        {"sandbox": "null"},
        {"mount_read_only": "none"},
        {"sandbox": True},
        {"mount_read_only": True},
        {"sandbox": False},
        {"mount_read_only": False},
    ]
    # Owning ordinary cleanup does not grant auxiliary admission.
    owner = idle_worker_cleanup_owner(auxiliary_scratch=unavailable != "cleanup")
    with owner, tool_runtime_context(reply):
        shell = _shell(paths, config)
        actor = job_actor(*toolkit_job_tools(shell, authored_name="shell").values(), name="code")
        model = ScriptedModel(
            [
                calls(tool_call("run_shell_command", "null", args="printf local", worker=None)),
                calls(tool_call("run_shell_command", "omitted", args="printf local")),
                calls(
                    *(
                        tool_call("run_shell_command", str(i), args=["touch", str(mark)], **kwargs)
                        for i, kwargs in enumerate(selectors)
                    ),
                ),
                answer("done"),
            ],
        )
        async with execution_resources(response=True):
            record = await run_job_turn(actor, model)
    [definition] = model.requests[0].tools
    assert "worker" not in definition.parameters["properties"]
    assert not mark.exists(), [t.result for t in record.tools if not t.is_error]
    assert [t.result for t in record.tools[:2]] == ["local", "local"]
    refused = record.tools[2:]
    assert len(refused) == len(selectors)
    assert all(t.is_error and "not executed" not in str(t.result) for t in refused)
