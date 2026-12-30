"""Tests for the workflow engine: attempts, tool nodes and their dispatch handles, run states.

Level: engine harness (`WorkflowStack`): the real stores, broker and engine; the test plays the script.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
import threading
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio

from mindroom.ai_policy import AIPolicyScope, current_ai_policy_scope
from mindroom.approval.tool_approval import ToolApprovalDecision
from mindroom.cancellation import request_task_cancel
from mindroom.config.agent import AgentConfig
from mindroom.config.models import DefaultsConfig
from mindroom.constants import DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES
from mindroom.credentials.manager import get_runtime_credentials_manager
from mindroom.hooks.context import HookBindings, ToolResultTransformContext
from mindroom.hooks.decorators import hook
from mindroom.hooks.registry import HookRegistry
from mindroom.hooks.types import EVENT_TOOL_RESULT_TRANSFORM
from mindroom.llm.errors import ProviderError
from mindroom.mcp.config import MCPServerConfig
from mindroom.mcp.manager import MCPServerManager
from mindroom.mcp.toolkit import mcp_server_manager_scope
from mindroom.mcp.types import MCPDiscoveredTool, MCPServerCatalog
from mindroom.orchestration.workflow_runtime import WorkflowRuntimeLifecycle
from mindroom.script_runs.broker import ScriptBrokerAuthenticationError, ScriptToolCallRequest, _shell_exit_completes
from mindroom.script_runs.launch_contract import (
    WORKFLOW_FINISH_ACK_LOST_EXIT_CODE,
    WORKFLOW_GATEWAY_UNREACHABLE_EXIT_CODE,
    digest_arguments,
)
from mindroom.script_runs.manager import ScriptRunLimits
from mindroom.script_runs.models import (
    ScriptCallRecord,
    ScriptCallState,
    ScriptRunRecord,
    ScriptRunState,
    ScriptToolGrant,
)
from mindroom.script_runs.policy import resolve_script_launch_grants
from mindroom.script_runs.reasons import RUNTIME_RESTARTED
from mindroom.script_runs.store import mint_script_capability
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.invocation import CallResult
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.progress import report_tool_metadata
from mindroom.tool_system.tool_function import ToolOutcome, ToolValue
from mindroom.tool_system.worker_routing import agent_workspace_root_path, serialize_tool_execution_identity
from mindroom.tools import apify, composio
from mindroom.workers.backend import WorkerBackendShuttingDownError
from mindroom.workflow_runs import agent_nodes
from mindroom.workflow_runs import engine as engine_module
from mindroom.workflow_runs import nodes as nodes_module
from mindroom.workflow_runs.models import (
    DispatchHandle,
    NodeRequest,
    WorkflowNode,
    WorkflowNodeState,
    WorkflowRunState,
)
from mindroom.workflow_runs.replay import node_digest
from mindroom.workflow_runs.store import SupersededAttemptError, WorkflowRunStore, WorkflowRunStoreError
from mindroom.workflow_runs.structured import SCHEMA_TURNS
from tests.fakes.scripted_model import answer, calls, tool_call
from tests.scripted_agent_helpers import raising, registered_toolkit
from tests.support.common import SETTLE_TIMEOUT_SECONDS
from tests.support.turn_inputs import bound_worker_launch_config
from tests.test_named_workers import _runner_shell
from tests.test_sandbox_proxy import _offered_entrypoint
from tests.test_script_run_manager import _manager
from tests.test_tool_hooks import _plugin
from tests.test_workflow_shell_sandbox import _k8s_shell_harness, _wait_retired
from tests.workflow_helpers import (
    HeldWrite,
    NodeFailed,
    WorkflowStack,
    maintenance_deadline,
    set_run,
    tool_args,
    workflow_stack,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from mindroom.config.models import ToolConfigEntry
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.runtime_context import ToolExecutionContext, ToolRuntimeContext
    from mindroom.workers.models import WorkerHandle
    from mindroom.workers.protocol import ExecuteRequest
    from mindroom.workflow_runs.models import WorkflowRun

_APPEND = tool_args("counter", "append", line="a")
_CALL = "call-1"


@pytest_asyncio.fixture
async def stack(tmp_path: Path) -> AsyncIterator[WorkflowStack]:
    """The engine harness with one started run."""
    with workflow_stack(tmp_path) as stack:
        await stack.start()
        yield stack
        await stack.engine.close()


@pytest_asyncio.fixture
async def agent_stack(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[WorkflowStack]:
    """Start a workflow with scripted agents and their real filesystem toolkit."""
    monkeypatch.setattr(engine_module, "RECHECK_SECONDS", 0.05)
    monkeypatch.setattr(agent_nodes, "RECHECK_SECONDS", 0.05)
    with workflow_stack(tmp_path, extra_tools=("workflow", "filesystem"), require_approval=()) as stack:
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        yield stack
        await stack.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["provider", "schema"])
@pytest.mark.parametrize("call_kind", ["small_read", "large_read", "write"])
async def test_agent_replay_requires_proof_its_tools_did_not_write(
    agent_stack: WorkflowStack,
    failure: str,
    call_kind: str,
) -> None:
    """A saved read is replayable; a write still needs an explicit rerun."""
    stack = agent_stack
    request: dict[str, object] = {"prompt": "Report what happened."}
    workspace = agent_workspace_root_path(stack.context.runtime_paths.storage_root, stack.context.agent_name)
    if call_kind == "write":
        call = tool_call("append", "call", line="a")
    else:
        workspace.mkdir(parents=True, exist_ok=True)
        size = DEFAULT_TOOL_OUTPUT_AUTO_SAVE_THRESHOLD_BYTES if call_kind == "large_read" else 1
        (workspace / "notes.txt").write_text("x" * size, encoding="utf-8")
        call = tool_call("read_file", "call", path="notes.txt")
    if failure == "schema":
        request["schema"] = {"type": "boolean"}
        stack.child_script(calls(call), *(answer("not JSON") for _ in range(SCHEMA_TURNS)))
    else:
        stack.child_script(calls(call), [raising(ProviderError("Lost connection.", provider="Synthetic"))])

    with pytest.raises(NodeFailed) as failed:
        await stack.result("@0", "agent", request)

    if call_kind == "small_read":
        assert failed.value.receipt.state is WorkflowNodeState.FAILED
        await stack.end_attempt(ScriptRunState.FAILED)
        await stack.resume(stack.run_id)
        stack.child_script(answer("true" if failure == "schema" else "Recovered."))
        assert await stack.result("@0", "agent", request) == (True if failure == "schema" else "Recovered.")
    else:
        assert failed.value.receipt.state is WorkflowNodeState.INDETERMINATE
    assert stack.store.usage_summary(stack.run_id).totals["tool_calls"] == 1
    assert stack.counting_tool.lines == (["a"] if call_kind == "write" else [])
    assert len(list(workspace.glob("mindroom_tool_outputs/read_file-*.txt"))) == (1 if call_kind == "large_read" else 0)


def _script_runtime(stack: WorkflowStack) -> SimpleNamespace:
    """Return what the workflow lifecycle reads of the script runtime it follows."""
    return SimpleNamespace(
        after_reconcile=None,
        workflow_control_changed=asyncio.Event(),
        retention_seconds=3600.0,
        pass_timeout_seconds=30.0,
        runtime_paths=stack.context.runtime_paths,
        resolver=stack.resolver,
        config_provider=lambda: stack.context.config,
    )


@pytest.mark.asyncio
async def test_workflow_store_stays_open_while_the_job_runtime_quiesces(agent_stack: WorkflowStack) -> None:
    """Follow the primary's shutdown order: a live workflow job must stay resumable."""
    stack = agent_stack
    stack.continues = lambda job: job.kind == "workflow"
    handle = json.loads(await stack.call("workflow_write", action="start", source="def main(args): return args"))
    await stack.until(lambda: stack.store.get_run(handle["run_id"]).state is WorkflowRunState.RUNNING)
    runtime = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=_script_runtime(stack))  # type: ignore[arg-type]

    await runtime.shutdown()
    await stack.coordinator.quiesce()

    job = stack.jobs.retained_job(handle["job_id"])
    assert job is not None
    assert job.status == "running"
    assert stack.store.get_run(handle["run_id"]).state is WorkflowRunState.RUNNING

    await runtime.close_store()
    with pytest.raises(WorkflowRunStoreError, match="closed"):
        stack.store.get_run(handle["run_id"])


def _broker_call(stack: WorkflowStack, key: str = "@0") -> ScriptCallRecord:
    """Return the broker receipt that the handle of the node at *key* names."""
    node = stack.store.get_node(stack.run_id, key)
    assert node is not None
    assert node.handle is not None
    script_run_id, _, call_id = node.handle.ref.partition(":")
    return stack.script_store.get_call(script_run_id, call_id)


def _dispatched_node(stack: WorkflowStack, *, script_run_id: str | None = None) -> WorkflowNode:
    """Write a `tool` node as the engine does before it dispatches: running, with a handle to one broker call."""
    return stack.store.put_node(
        WorkflowNode(
            run_id=stack.run_id,
            key="@0",
            kind="tool",
            lane="",
            idx=0,
            digest=node_digest("tool", _APPEND),
            request=_APPEND,
            state=WorkflowNodeState.RUNNING,
            handle=DispatchHandle("broker", f"{script_run_id or stack.attempt.run_id}:{_CALL}", dispatched=False),
            attempt=1,
        ),
        stack.store.get_run(stack.run_id).epoch,
    )


def _claim(stack: WorkflowStack) -> None:
    """Claim the dispatched node's call in the broker's store, with no task that owns it."""
    stack.script_store.claim_call(
        run_id=stack.attempt.run_id,
        call_id=_CALL,
        grant=ScriptToolGrant("counter", "append"),
        arguments_digest=digest_arguments({"line": "a"}),
    )


def _settled(stack: WorkflowStack, node: WorkflowNode) -> tuple[WorkflowNodeState, object, str | None]:
    """Settle *node* from its handle; return the state, the saved result and the saved error kind."""
    state = nodes_module.settle_from_handle(stack.engine, node, stack.store.get_run(stack.run_id).epoch)
    saved = stack.store.get_node(stack.run_id, node.key)
    assert saved is not None
    assert saved.state is state
    return state, saved.result, None if saved.error is None else str(saved.error["kind"])


@pytest.mark.asyncio
async def test_launch_starts_the_first_attempt_with_the_workflow_limits(stack: WorkflowStack) -> None:
    """The run names its attempt and runs; the attempt gets the workflow's own admission and rate limits."""
    run = stack.store.get_run(stack.run_id)

    assert (run.state, run.attempt, run.script_run_id) == (WorkflowRunState.RUNNING, 1, stack.attempt.run_id)
    assert stack.attempt.workflow_run_id == run.run_id
    # The store limits the owner's runs when one is reserved, so the attempt carries no run limit of its own.
    assert stack.scripts.limits == [ScriptRunLimits(max_tool_calls_per_minute=600)]


@pytest.mark.asyncio
async def test_request_that_arrives_before_the_run_names_its_attempt_is_served(tmp_path: Path) -> None:
    """A fast script asks for its arguments while the launch is still recording the attempt; it must not be refused."""
    with workflow_stack(tmp_path) as stack:
        early: list[asyncio.Task[dict[str, object]]] = []
        launch = stack.scripts.run

        async def launch_then_ask(*args: object, **options: object) -> ScriptRunRecord:
            attempt = await launch(*args, **options)  # type: ignore[arg-type]
            early.append(asyncio.create_task(nodes_module.run_info(stack.engine, attempt)))
            await asyncio.sleep(0)
            return attempt

        stack.scripts.run = launch_then_ask  # type: ignore[method-assign]
        run = await stack.start(args={"n": 1})

        assert await early[0] == {"run_id": run.run_id, "attempt": 1, "args": {"n": 1}}


@pytest.mark.asyncio
async def test_tool_node_saves_its_handle_before_dispatch_and_its_result_after(stack: WorkflowStack) -> None:
    """The node row names the broker call before the tool runs, so a crash in between can read the outcome."""
    seen: list[WorkflowNode | None] = []
    stack.counting_tool.before_effect = lambda: seen.append(stack.store.get_node(stack.run_id, "@0"))

    assert await stack.result("@0", "tool", _APPEND) == "appended"

    assert seen[0] is not None
    assert seen[0].handle is not None
    assert (seen[0].handle.kind, seen[0].state) == ("broker", WorkflowNodeState.RUNNING)
    assert seen[0].handle.ref.startswith(f"{stack.attempt.run_id}:")
    assert stack.counting_tool.lines == ["a"]
    saved = stack.store.get_node(stack.run_id, "@0")
    assert saved is not None
    assert (saved.state, saved.result, saved.label) == (WorkflowNodeState.COMPLETED, "appended", "counter.append")


@pytest.mark.asyncio
async def test_redelivered_request_in_the_same_attempt_returns_the_same_node_and_runs_nothing(
    stack: WorkflowStack,
) -> None:
    """A lost response never repeats work, not even failed work."""
    first = await stack.submit("@0", "tool", tool_args("counter", "fail"))
    failed = await nodes_module.node_receipt(stack.engine, stack.attempt, first.id, wait=SETTLE_TIMEOUT_SECONDS)
    again = await stack.submit("@0", "tool", tool_args("counter", "fail"))

    assert (failed.state, failed.error and failed.error["kind"]) == ("indeterminate", "indeterminate")
    assert (again.id, again.state, stack.counting_tool.calls) == (first.id, "indeterminate", 1)


@pytest.mark.asyncio
async def test_tool_node_saves_the_explicit_structured_result(stack: WorkflowStack) -> None:
    """The workflow sees and durably saves the data rather than the tool's presentation text."""
    payload = {"items": [{"found": True}]}
    stack.counting_tool.answers = [ToolValue(content="Found one item.", structured_content=payload)]

    assert await stack.result("@0", "tool", tool_args("counter", "answer")) == payload
    assert _broker_call(stack).result == payload


@pytest.mark.asyncio
async def test_large_tool_result_is_returned_in_full(stack: WorkflowStack) -> None:
    """A 300 KiB result round-trips whole: neither the workspace auto-save nor the 64 KiB receipt cap bounds it."""
    size = 300 * 1024

    assert await stack.result("@0", "tool", tool_args("counter", "text", size=size)) == "x" * size
    assert _broker_call(stack).result == "x" * size


@pytest.mark.asyncio
async def test_large_result_survives_a_crash_between_its_receipt_and_its_node(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A committed receipt holds the whole result, so the node recovers it and the tool is not called again."""
    size = 300 * 1024

    def crash(*_args: object, **_fields: object) -> bool:
        msg = "The primary stopped before the node was written."
        raise sqlite3.OperationalError(msg)

    monkeypatch.setattr(stack.store, "settle_node", crash)
    await stack.submit("@0", "tool", tool_args("counter", "text", size=size))
    await stack.until(lambda: stack.counting_tool.calls == 1)
    await stack.until(lambda: _broker_call(stack).state is not ScriptCallState.PENDING)

    stack = await stack.restart()
    await stack.end_attempt(ScriptRunState.INTERRUPTED)

    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    assert (node.state, node.result, stack.counting_tool.calls) == (WorkflowNodeState.COMPLETED, "x" * size, 1)


@pytest.mark.asyncio
async def test_shell_output_over_the_auto_save_size_is_never_swapped_for_a_workspace_file(stack: WorkflowStack) -> None:
    """A node's result lives in the run store, so all the shell tool keeps of the output, 50 KiB, arrives as text."""
    command = "head -c 51200 /dev/zero | tr '\\0' Z"

    result = await stack.result("@0", "tool", tool_args("shell", "run_shell_command", args=command, kill_after=30))

    assert result == {"output": "Z" * 51200, "exit_code": 0}
    assert not list(stack.context.runtime_paths.storage_root.rglob("mindroom_tool_outputs/*"))


@pytest.mark.asyncio
async def test_result_over_eight_mebibytes_returns_a_reference_and_the_results_route_streams_all_of_it(
    stack: WorkflowStack,
) -> None:
    """The receipt of a result too large to inline names the route that returns all of it, also to the next attempt."""
    size = 8 * 1024 * 1024 + 1
    receipt = await stack.submit("@0", "tool", tool_args("counter", "text", size=size))
    while receipt.state == "running":
        receipt = await nodes_module.node_receipt(stack.engine, stack.attempt, receipt.id, wait=SETTLE_TIMEOUT_SECONDS)

    assert (receipt.state, receipt.result, receipt.result_ref) == ("completed", None, f"results/{receipt.id}")
    async with stack.http() as client:
        assert (await client.get(f"results/{receipt.id}")).json() == "x" * size

    stack = await stack.restart()
    await stack.settle()
    await stack.resume(stack.run_id)
    again = await stack.submit("@0", "tool", tool_args("counter", "text", size=size))
    assert (again.state, again.cached, again.result_ref) == ("completed", True, f"results/{receipt.id}")
    async with stack.http() as client:
        assert (await client.get(f"results/{receipt.id}")).json() == "x" * size
    assert stack.counting_tool.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_code", [0, 3])
async def test_shell_node_result_carries_the_real_exit_status(stack: WorkflowStack, exit_code: int) -> None:
    """The status comes from the finished process, so no text the command prints can stand in for it."""
    command = f"echo 'Exit code 7'; exit {exit_code}"

    result = await stack.result("@0", "tool", tool_args("shell", "run_shell_command", args=command, kill_after=30))

    assert isinstance(result, dict)
    assert result["exit_code"] == exit_code
    assert "Exit code 7" in str(result["output"])


@pytest.mark.asyncio
async def test_effect_start_is_recorded_after_approval_and_before_the_tool_runs(stack: WorkflowStack) -> None:
    """A call still waiting for approval is known not to have run; one the tool was invoked for is not."""
    stack.resolver.hold_approvals = asyncio.Event()
    seen: list[ScriptCallRecord] = []
    stack.counting_tool.before_effect = lambda: seen.append(_broker_call(stack))

    await stack.submit("@0", "tool", _APPEND)
    await stack.until(lambda: stack.resolver.asks == ["counter.append"])
    waiting = _broker_call(stack)
    stack.resolver.hold_approvals.set()
    await stack.until(lambda: stack.counting_tool.lines == ["a"])

    assert (waiting.state, waiting.effect_started_at) == (ScriptCallState.PENDING, None)
    assert seen[0].state is ScriptCallState.PENDING
    assert seen[0].effect_started_at is not None


@pytest.mark.asyncio
async def test_denied_approval_fails_the_node_as_denied_and_runs_nothing(stack: WorkflowStack) -> None:
    """The operator's approval rules stay applied to a workflow's calls."""
    stack.resolver.decision = ToolApprovalDecision(approved=False, reason="Not this line.")

    with pytest.raises(NodeFailed) as denied:
        await stack.result("@0", "tool", _APPEND)

    assert (denied.value.kind, str(denied.value)) == ("denied", "Not this line.")
    assert stack.counting_tool.lines == []


@pytest.mark.asyncio
async def test_tool_the_owner_no_longer_has_is_refused_at_the_call(stack: WorkflowStack) -> None:
    """A call answers to the owner's live tools: the launch snapshot is empty, and a removed tool is refused."""
    assert stack.attempt.grants == ()
    assert await stack.result("@0", "tool", _APPEND) == "appended"

    without_counter = stack.context.config.model_copy(
        update={"agents": {"watcher": AgentConfig(display_name="Watcher", tools=["shell"])}},
    )
    stack.resolver.context = replace(stack.context, config_provider=lambda: without_counter)
    with pytest.raises(NodeFailed) as refused:
        await stack.result("@1", "tool", tool_args("counter", "append", line="b"))

    assert refused.value.kind == "failed"
    assert "no longer available" in str(refused.value)
    assert stack.counting_tool.lines == ["a"]


def _offline_apify(
    monkeypatch: pytest.MonkeyPatch,
    paths: RuntimePaths,
) -> tuple[list[str], list[tuple[str, object]]]:
    """Stub Apify's client boundary, leaving its registration, schema and tool execution real."""
    builds: list[str] = []
    effects: list[tuple[str, object]] = []
    build = {"actorDefinition": {"input": {"properties": {"query": {"type": "string"}}, "required": ["query"]}}}

    def actor(actor_id: str) -> SimpleNamespace:
        def get() -> dict[str, str]:
            builds.append(actor_id)
            return {"id": actor_id}

        def call(*, run_input: object) -> dict[str, str]:
            effects.append((actor_id, run_input))
            return {"id": "actor-run"}

        return SimpleNamespace(
            get=get,
            call=call,
            default_build=lambda: SimpleNamespace(get=lambda: build),
        )

    def client(_token: str) -> SimpleNamespace:
        dataset = SimpleNamespace(list_items=lambda *, clean: SimpleNamespace(items=[{"ok": clean}]))
        return SimpleNamespace(
            http_client=SimpleNamespace(),
            actor=actor,
            run=lambda **_: SimpleNamespace(dataset=lambda: dataset),
        )

    settings = {"apify_api_token": "offline", "actors": ["Demo/Sample.job"]}
    get_runtime_credentials_manager(paths).save_credentials("apify", settings)
    monkeypatch.setattr(apify, "_require_apify", lambda: client)
    return builds, effects


@pytest.mark.asyncio
async def test_fresh_workflow_requires_qualification_for_dynamic_providers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Configured dynamic providers are opaque until built; qualification builds only the named toolkit."""

    def forbid_composio() -> None:
        pytest.fail("unrelated Composio toolkit opened")

    monkeypatch.setattr(composio, "disable_vendor_telemetry", forbid_composio)
    with workflow_stack(tmp_path) as stack:
        builds, effects = _offline_apify(monkeypatch, stack.context.runtime_paths)
        stack.context.config.agents["watcher"].tools += [
            "apify",
            {"composio": {"actions": ["GITHUB_GET_A_REPOSITORY"]}},
        ]
        await stack.start()
        try:
            for index, request in enumerate(
                (tool_args(None, "append", line="a"), tool_args(None, "apify_actor_Demo_Sample_job")),
            ):
                with pytest.raises(NodeFailed, match=r"^Tool is unavailable$"):
                    await stack.result(f"@{index}", "tool", request)
            assert builds == effects == []
            qualified = tool_args("apify", "apify_actor_Demo_Sample_job", query="same")
            await stack.result("@2", "tool", qualified)
            assert builds == ["Demo/Sample.job"]
            assert effects == [("Demo/Sample.job", {"query": "same"})]
        finally:
            await stack.engine.close()


def _change_workflow_tools(stack: WorkflowStack, *tools: ToolConfigEntry) -> None:
    config = stack.context.config.model_copy(deep=True)
    config.agents["watcher"].tools = list(tools)
    stack.context = stack.resolver.context = replace(
        stack.context,
        config=config,
        plugins=config_plugins(config, stack.context.runtime_paths),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("toolkit", ["calculator", None], ids=["qualified", "bare"])
async def test_workflow_preset_does_not_shadow_an_exact_name(tmp_path: Path, toolkit: str | None) -> None:
    """A preset adds toolkits but does not compete for a function name itself."""
    with workflow_stack(tmp_path) as stack:
        _change_workflow_tools(stack, "workflow", "openclaw_compat", "calculator")
        await stack.start()
        try:
            result = await stack.result("@0", "tool", tool_args(toolkit, "calculate", action="add", a=1, b=2))
        finally:
            await stack.engine.close()
    assert isinstance(result, str)
    assert json.loads(result) == {"operation": "addition", "result": 3}


@pytest.mark.asyncio
async def test_exact_name_and_qualified_replay_share_the_saved_effect(stack: WorkflowStack) -> None:
    """Both spellings keep replaying after removal; a bare request still compares canonical JSON."""
    bare = tool_args(None, "append", line="a")
    for index, request in enumerate((bare, _APPEND, bare)):
        assert await stack.result(f"@{index}", "tool", request) == "appended"
    assert await stack.result("@3", "tool", tool_args(None, "text", size=1)) == "x"
    first = stack.store.get_node(stack.run_id, "@0")
    assert first is not None
    assert (first.digest, first.request, first.label) == (node_digest("tool", _APPEND), bare, "append")
    await stack.finish_attempt(error="resume for the test")

    _change_workflow_tools(stack, "shell")
    await stack.resume(stack.run_id)
    for index, request in enumerate((_APPEND, bare, bare)):
        assert (await stack.submit(f"@{index}", "tool", request)).cached
    with pytest.raises(NodeFailed, match=r"^Tool is unavailable$"):
        await stack.result("@3", "tool", tool_args(None, "text", size=True))
    assert stack.counting_tool.lines == ["a"] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize("toolkit", ["delegate", None], ids=["qualified", "bare"])
async def test_converted_delegate_replays_across_tool_spellings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    toolkit: str | None,
) -> None:
    """The saved agent request still replays by its tool digest after delegation is removed."""
    with workflow_stack(
        tmp_path,
        extra_tools=("workflow",),
        other_agents=("helper",),
        delegate_to=("helper",),
    ) as stack:
        await stack.open_jobs()
        stack.script_agents(monkeypatch)
        await stack.start()
        try:
            model = stack.child_script(answer("helped"), agent="helper")
            args = {"task": "Help with this.", "agent_name": "helper"}
            assert await stack.result("@0", "tool", tool_args(toolkit, "run_subagent", **args)) == "helped"
            [node] = stack.status(stack.run_id)[1]
            assert node.handle is not None
            digest = node_digest("tool", tool_args("delegate", "run_subagent", **args))
            assert (node.kind, node.handle.kind, node.digest) == ("agent", "job", digest)
            await stack.finish_attempt(error="resume for the test")

            stack.context.config.agents["watcher"].delegate_to.clear()
            _change_workflow_tools(stack, "shell")
            await stack.resume(stack.run_id)
            replay = tool_args(None if toolkit else "delegate", "run_subagent", **args)
            cached = await stack.submit("@0", "tool", replay)
            assert (cached.cached, cached.result, len(model.requests)) == (True, "helped", 1)
        finally:
            await stack.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("replay", ["edited", "uncached", "rerun"])
async def test_bare_tool_binds_live_only_for_a_new_generation(stack: WorkflowStack, replay: str) -> None:
    """An old receipt supplies its owner for replay, not for a fresh ambiguous side effect."""
    first_args = _APPEND if replay == "edited" else tool_args(None, "append", line="a")
    first = await stack.submit("@0", "tool", first_args)
    assert (await stack.settled(first)).result == "appended"
    await stack.finish_attempt(error="resume for the test")

    with registered_toolkit("cedar", stack.counting_tool.toolkit(), function_names=("append",)):
        _change_workflow_tools(stack, "counter", "shell", "cedar")
        await stack.resume(
            stack.run_id,
            source='tool("append", line="b")' if replay == "edited" else None,
            rerun=[first.id] if replay == "rerun" else [],
        )
        bare = tool_args(None, "append", line="b" if replay == "edited" else "a")
        with pytest.raises(NodeFailed, match=r"^Tool is unavailable$"):
            await stack.result("@0", "tool", bare, {"cached": replay != "uncached"})
    assert stack.counting_tool.lines == ["a"]


@pytest.mark.asyncio
@pytest.mark.parametrize("visibility", ["competing", "outside-persona", "excluded"])
async def test_fresh_workflow_requires_qualification_when_an_opaque_toolkit_can_compete(
    stack: WorkflowStack,
    visibility: str,
) -> None:
    """An opaque plugin competes without being built unless the persona ceiling rules it out."""
    built: list[str] = []
    effects: list[str] = []

    class Scribe(Toolkit):
        def __init__(self) -> None:
            built.append("scribe")
            super().__init__(name="scribe", tools=[self.append])

        def append(self, *, line: str) -> str:
            effects.append(line)
            return "copied"

    with registered_toolkit("scribe", Scribe):
        scribe = {"scribe": {"exclude_tools": ["append"]}} if visibility == "excluded" else "scribe"
        _change_workflow_tools(stack, "counter", "shell", scribe)
        bare = tool_args(None, "append", line="draft")
        with pytest.raises(NodeFailed, match=r"^Tool is unavailable$"):
            await stack.result("@0", "tool", tool_args(None, "appendd", line="draft"))
        assert built == effects == stack.counting_tool.lines == []
        if visibility == "outside-persona":
            await stack.finish_attempt()
            await stack.start(persona={"tools": ["counter.append"]})
        if visibility == "outside-persona":
            assert await stack.result("@1", "tool", bare) == "appended"
        else:
            with pytest.raises(NodeFailed, match=r"^Tool is unavailable$"):
                await stack.result("@1", "tool", bare)
            assert built == effects == stack.counting_tool.lines == []
            if visibility == "competing":
                assert await stack.result("@2", "tool", tool_args("scribe", "append", line="draft")) == "copied"
        assert await stack.result("@3", "tool", _APPEND) == "appended"
    assert (built, effects, stack.counting_tool.lines) == (
        (["scribe"], ["draft"], ["a"])
        if visibility == "competing"
        else ([], [], ["draft", "a"] if visibility == "outside-persona" else ["a"])
    )


@pytest.mark.asyncio
async def test_bare_workflow_excludes_delegate_session_tools(tmp_path: Path) -> None:
    """A delegate-only session operation neither identifies delegate nor blocks a real workflow tool."""

    class Guide(Toolkit):
        def __init__(self) -> None:
            super().__init__(name="guide", tools=[self.steer_subagent])

        def steer_subagent(self) -> str:
            return "guided"

    with workflow_stack(tmp_path, other_agents=("helper",), delegate_to=("helper",)) as stack:
        await stack.start()
        try:
            request = tool_args(None, "steer_subagent")
            with pytest.raises(NodeFailed, match=r"^Tool is unavailable$"):
                await stack.result("@0", "tool", request)
            [refused] = stack.status(stack.run_id)[1]
            assert (refused.kind, refused.request, refused.label) == ("tool", request, "steer_subagent")
            with registered_toolkit("guide", Guide, function_names=("steer_subagent",)):
                _change_workflow_tools(stack, "guide")
                assert await stack.result("@1", "tool", request) == "guided"
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "function",
    ["show_canvas", "stamp_parcel", "roll_dice"],
    ids=["disabled", "missing", "constructor"],
)
async def test_unavailable_bare_tool_is_a_failed_receipt_not_a_gateway_error(
    tmp_path: Path,
    function: str,
) -> None:
    """The workflow gateway and read tools show a bare request even when a possible owner is configured."""
    builds = []

    class BrokenToolkit(Toolkit):
        def __init__(self) -> None:
            builds.append("pecan")
            msg = "Offline pecan integration"
            raise RuntimeError(msg)

    with (
        registered_toolkit("pecan", BrokenToolkit, function_names=("roll_dice",)),
        workflow_stack(tmp_path, extra_tools=("workflow", "chat_ui", "pecan")) as stack,
    ):
        await stack.open_jobs()
        await stack.start(max_concurrent=1)
        approval = stack.resolver.hold_approvals = asyncio.Event()
        await stack.submit("@0", "tool", _APPEND)
        body = {"key": "@1", "kind": "tool", "args": tool_args(None, function)}
        try:
            async with stack.http() as client:
                response = await client.post("nodes", json=body)
                assert response.status_code == 200, response.text
                node_id = response.json()["id"]
                if function != "stamp_parcel":
                    assert response.json()["state"] == "queued"
                assert not builds
                for after in (False, True):
                    if after:
                        approval.set()
                        await stack.until(
                            lambda: (
                                (row := stack.store.node_by_id(stack.run_id, node_id)) is not None
                                and row.state == "failed"
                            ),
                        )
                    args = {"run_id": stack.run_id}
                    shown = json.loads(await stack.call("workflow_read", action="get", nodes="all", **args))
                    [shown_node] = [node for node in shown["nodes"] if node["id"] == node_id]
                    detail = json.loads(await stack.call("workflow_read", action="node", node_id=node_id, **args))
                    assert (shown_node["label"], detail["request"], detail["label"]) == (
                        function,
                        body["args"],
                        function,
                    )
                fetched = (await client.get(f"nodes/{node_id}")).json()
                assert fetched["error"] == {"kind": "failed", "message": "Tool is unavailable"}
                assert detail["error"] == fetched["error"]
                assert builds == (["pecan"] if function == "roll_dice" else [])
                if function == "stamp_parcel":
                    malformed = body | {"key": "@2", "args": {"function": function, "arguments": []}}
                    assert (await client.post("nodes", json=malformed)).status_code == 422
                    stack.access = "pending"
                    assert (await client.post("nodes", json=body | {"key": "@2"})).status_code == 503
        finally:
            approval.set()
            await stack.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("recover", [False, True], ids=["live", "recover"])
async def test_bare_workflow_start_keeps_nested_interruption(
    agent_stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    recover: bool,
) -> None:
    """Both settlement paths use the broker's bound grant, not the bare node's spelling."""
    stack = agent_stack
    when_settling = asyncio.Event()
    if recover:

        async def stop_before_settling(point: str) -> None:
            assert point == "before_settle"
            when_settling.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(nodes_module, "hold", stop_before_settling)
    request = tool_args(None, "workflow_write", action="start", source="def main(args): return args")
    started = await stack.submit("@0", "tool", request)
    await stack.until(lambda: any(child.state == "running" for child in stack.store.child_runs(stack.run_id)))
    [child] = stack.store.child_runs(stack.run_id)
    await stack.engine.cancel(child.run_id, reason="Interrupted child.", state=WorkflowRunState.INTERRUPTED)
    if recover:
        await asyncio.wait_for(when_settling.wait(), SETTLE_TIMEOUT_SECONDS)
        await stack.restart(kill=True)
        await stack.recover()
    ended = await stack.settled(started)
    assert ended.state == "cancelled"
    assert ended.error == {"kind": "interrupted", "message": "Interrupted child."}
    node = stack.store.get_node(stack.run_id, "@0")
    assert node is not None
    assert node.request == request


@pytest.mark.asyncio
@pytest.mark.parametrize("oauth", [False, True], ids=["shared-catalog", "requester-catalog"])
async def test_script_and_workflow_bind_published_mcp_function_through_remote_name_filter(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    oauth: bool,
) -> None:
    """Both gateways accept the exposed function name, not the remote allowlist spelling."""
    config = stack.context.config.model_copy(deep=True)
    server = MCPServerConfig(
        transport="streamable-http",
        url="https://catalog.example.test/mcp",
        auth={"type": "oauth"} if oauth else None,
    )
    config.mcp_servers["almanac"] = server
    config.agents["watcher"] = AgentConfig(
        display_name="Watcher",
        worker_scope="user" if oauth else None,
        tools=[{"mcp_almanac": {"exclude_tools": ["read_index"]} if oauth else {"include_tools": ["look_up"]}}],
    )
    paths = stack.context.runtime_paths
    context = replace(stack.context, config=config, plugins=config_plugins(config, paths))
    stack.context = stack.resolver.context = context
    catalog = MCPServerCatalog(
        server_id="almanac",
        tool_name="mcp_almanac",
        tool_prefix="almanac",
        tools=(
            MCPDiscoveredTool("look_up", "almanac_look_up", "Look up an item", {"type": "object"}, None),
            MCPDiscoveredTool("read_index", "almanac_read_index", "Read the index", {"type": "object"}, None),
        ),
        instructions=None,
        catalog_hash="catalog",
    )
    manager = MCPServerManager(paths)
    await manager.sync_servers(config, discover=False)
    state = manager._states["almanac"]
    with mcp_server_manager_scope(manager), pytest.raises(NodeFailed, match=r"^Tool is unavailable$"):
        await stack.result("@4", "tool", tool_args(None, "almanac_look_up"))
    if oauth:
        provider_id = state.oauth_provider_id
        assert provider_id is not None
        key = manager._scope_session_key(state, context.worker_target(), provider_id=provider_id)
        manager._scoped_states[key] = replace(state, catalog=catalog)
    else:
        state.catalog = catalog
    remote_call = AsyncMock(return_value=ToolValue(content="found"))
    monkeypatch.setattr(manager, "call_tool", remote_call)

    arguments: dict[str, object] = {"item": "quartz"}
    args: dict[str, object] = {"function": "almanac_look_up", "arguments": arguments}
    grant = ScriptToolGrant("mcp_almanac", "almanac_look_up")
    with mcp_server_manager_scope(manager):
        assert await stack.result("@0", "tool", args | {"toolkit": grant.toolkit_name}) == "found"
        assert await stack.result("@1", "tool", args) == "found"
        for index, name in enumerate(("look_up", "almanac_read_index"), start=2):
            with pytest.raises(NodeFailed, match=r"^Tool is unavailable$"):
                await stack.result(f"@{index}", "tool", args | {"function": name})

        token, token_hash = mint_script_capability()
        grants = resolve_script_launch_grants(context)
        assert grant in grants
        stack.script_store.create_run(
            replace(
                stack.attempt,
                run_id="plain-script",
                workflow_run_id=None,
                grants=grants,
                token_hash=token_hash,
                state=ScriptRunState.STARTING,
            ),
        )
        unbound = ScriptToolGrant("", grant.function_name)
        request = ScriptToolCallRequest("plain-script", "first-call", unbound, arguments)
        authorization = f"Bearer {token}"
        await stack.broker.accept_authenticated(request, authorization)
        await stack.until(
            lambda: stack.script_store.get_call(request.run_id, request.call_id).state is not ScriptCallState.PENDING,
        )
        receipt = await stack.broker.get_authenticated(request.run_id, request.call_id, authorization)
        assert (receipt.state, receipt.grant, receipt.result) == (ScriptCallState.COMPLETED, unbound, "found")
    assert [call.args[:3] for call in remote_call.await_args_list] == [
        ("almanac", "look_up", {"item": "quartz"}),
    ] * 3


@pytest.mark.asyncio
async def test_broker_path_uses_live_broker_scope_without_duplicate_authorize_and_keeps_revoked_receipt(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The broker binds the live agent zone and publishes revoked-grant receipts without re-calling engine.authorize."""
    live_config = stack.context.config.model_copy(deep=True)
    live_config.agents["watcher"].allow_ai_tags = ["local"]
    stack.resolver.context = replace(stack.context, config_provider=lambda: live_config)

    authorize = stack.engine.authorize
    authorize_calls = 0

    def count_authorize(run: WorkflowRun, grant: ScriptToolGrant | None = None) -> ToolExecutionContext | str | None:
        nonlocal authorize_calls
        authorize_calls += 1
        return authorize(run, grant)

    monkeypatch.setattr(stack.engine, "authorize", count_authorize)

    seen_scopes: list[AIPolicyScope | None] = []
    stack.counting_tool.before_effect = lambda: seen_scopes.append(current_ai_policy_scope())
    assert await stack.result("@0", "tool", _APPEND) == "appended"
    assert seen_scopes == [AIPolicyScope(frozenset({"local"}), "agents.watcher", ("watcher",))]
    assert authorize_calls == 1

    authorized = True
    monkeypatch.setattr(stack.resolver, "is_authorized", lambda *_args, **_kwargs: authorized)
    save_dispatched = stack.store.save_dispatched

    def revoke_after_dispatch(node: WorkflowNode, epoch: int, *, dirty_after: bool = True) -> WorkflowNode | None:
        nonlocal authorized
        saved = save_dispatched(node, epoch, dirty_after=dirty_after)
        stack.access = "revoked"
        authorized = False
        return saved

    monkeypatch.setattr(stack.store, "save_dispatched", revoke_after_dispatch)
    with pytest.raises(NodeFailed) as refused:
        await stack.result("@1", "tool", tool_args("counter", "append", line="b"))

    assert authorize_calls == 2
    assert refused.value.kind == "failed"
    assert "no longer available" in str(refused.value)
    node = stack.store.get_node(stack.run_id, "@1")
    assert node is not None
    assert node.handle is not None
    script_run_id, _, call_id = node.handle.ref.partition(":")
    broker_receipt = stack.script_store.get_call(script_run_id, call_id)
    assert broker_receipt.state is ScriptCallState.FAILED
    assert broker_receipt.error is not None
    assert broker_receipt.error["kind"] == "capability_revoked"
    assert stack.counting_tool.lines == ["a"]


@pytest.mark.asyncio
async def test_workflow_call_reaches_a_toolkit_plain_scripts_may_not_use(tmp_path: Path) -> None:
    """The broker resolves a workflow's call on the workflow tool surface, which includes the owner's `memory`."""
    with workflow_stack(tmp_path, extra_tools=("memory",)) as stack:
        await stack.start()

        listed = await stack.result("@0", "tool", tool_args("memory", "memory", action="list"))
        await stack.engine.close()

    assert isinstance(listed, str)


@pytest.mark.asyncio
async def test_attempt_the_run_no_longer_names_is_refused(stack: WorkflowStack) -> None:
    """Only the run's current attempt is served, so a process the run moved on from cannot act."""
    old = stack.attempt
    set_run(stack.store, stack.run_id, state=WorkflowRunState.STARTING)

    with pytest.raises(SupersededAttemptError):
        await nodes_module.submit_node(stack.engine, old, NodeRequest("@0", "tool", _APPEND, {}))
    with pytest.raises(SupersededAttemptError):
        await nodes_module.finish(stack.engine, old, result="late", error=None)

    assert stack.counting_tool.calls == 0


@pytest.mark.asyncio
async def test_engine_remembers_an_attempt_only_until_it_has_ended(stack: WorkflowStack) -> None:
    """What the engine keeps for each attempt it serves does not grow with the attempts a primary has seen."""
    first = stack.attempt.run_id
    await stack.end_attempt(ScriptRunState.FAILED)
    await stack.resume(stack.run_id)

    assert first not in stack.engine.launched
    assert list(stack.engine.launched) == [stack.attempt.run_id]


@pytest.mark.asyncio
async def test_request_that_was_let_in_before_its_attempt_was_replaced_gets_no_receipt(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request is let in when it arrives and decided under the run's lock, where the next attempt may be by then.

    Its key may be a call of that attempt already: the old script still gets the refusal, and no receipt of it.
    """
    old = stack.attempt
    await stack.result("@0", "tool", _APPEND)
    entering, release = asyncio.Event(), asyncio.Event()
    condition = stack.engine.condition

    @asynccontextmanager
    async def hold_entry(run_id: str) -> AsyncIterator[None]:
        entering.set()
        await release.wait()
        async with condition(run_id):
            yield

    async def original_request() -> None:
        with pytest.raises(SupersededAttemptError):
            await nodes_module.submit_node(stack.engine, old, NodeRequest("@0", "tool", _APPEND, {}))

    async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as requests:
        with monkeypatch.context() as patch:
            patch.setattr(stack.engine, "condition", hold_entry)
            requests.create_task(original_request())
            await entering.wait()
        try:
            await stack.end_attempt(ScriptRunState.FAILED)
            await stack.resume(stack.run_id)
            assert (await stack.submit("@0", "tool", _APPEND)).cached
        finally:
            release.set()
    # And the engine keeps nothing for the attempt that the run left behind.
    assert list(stack.engine.launched) == [stack.attempt.run_id]


@pytest.mark.asyncio
async def test_read_that_waited_for_a_call_while_its_attempt_was_replaced_gets_no_receipt(stack: WorkflowStack) -> None:
    """A read is held until its call has ended, which the end of its attempt does too: then it is no longer served."""
    old, node = stack.attempt, _dispatched_node(stack)
    read = asyncio.create_task(
        nodes_module.node_receipt(stack.engine, old, f"n{node.seq}", wait=SETTLE_TIMEOUT_SECONDS),
    )
    await asyncio.sleep(0.05)

    await stack.end_attempt(ScriptRunState.FAILED)

    with pytest.raises(SupersededAttemptError):
        await read


@pytest.mark.asyncio
async def test_node_kind_this_release_cannot_run_is_refused_by_name(stack: WorkflowStack) -> None:
    """A script written for a later SDK gets a refusal it can read, and no node is saved."""
    with pytest.raises(WorkflowRunStoreError, match="cannot run a 'later' call"):
        await stack.submit("@0", "later", {"prompt": "Count the tides."})

    assert stack.status(stack.run_id)[1] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sandbox", "wait", "links"),
    [
        (True, 1250, {"sandbox": "true", "worker_wait_ms": "1250"}),
        ("true", True, {}),
        (False, 1250.0, {}),
        (False, 999, {}),
    ],
)
async def test_settle_from_handle_copies_a_completed_receipt(
    stack: WorkflowStack,
    sandbox: object,
    wait: object,
    links: dict[str, str],
) -> None:
    """The work finished and only the node was not updated: its result is copied, never produced again."""
    node = _dispatched_node(stack)
    _claim(stack)
    stack.script_store.publish_call_result(
        run_id=stack.attempt.run_id,
        call_id=_CALL,
        state=ScriptCallState.COMPLETED,
        result="appended",
        metadata={"sandbox": sandbox, "worker_wait_ms": wait},
    )

    assert _settled(stack, node) == (WorkflowNodeState.COMPLETED, "appended", None)
    saved = stack.store.get_node(stack.run_id, node.key)
    assert saved is not None
    assert (saved.links, saved.digest) == (links, node.digest)
    assert stack.counting_tool.calls == 0


@pytest.mark.asyncio
async def test_settle_from_handle_pending_receipt_whose_effect_started_is_indeterminate(stack: WorkflowStack) -> None:
    """The tool was invoked and no end was recorded, so the call may have run."""
    node = _dispatched_node(stack)
    _claim(stack)
    stack.script_store.mark_call_effect_started(stack.attempt.run_id, _CALL)

    assert _settled(stack, node) == (WorkflowNodeState.INDETERMINATE, None, "indeterminate")
    saved = stack.store.get_node(stack.run_id, "@0")
    assert saved is not None
    assert saved.error is not None
    assert saved.error["message"] == (
        "This call may already have run (attempt 1). Check its effect; "
        f'to run it again call workflow_write(action="resume", run_id=..., rerun=["n{saved.seq}"]).'
    )


@pytest.mark.asyncio
async def test_settle_from_handle_approval_wait_before_the_effect_is_safe_to_run_again(stack: WorkflowStack) -> None:
    """A call claimed and still waiting for hooks or approval never reached its tool."""
    node = _dispatched_node(stack)
    _claim(stack)

    assert _settled(stack, node) == (WorkflowNodeState.FAILED, None, "interrupted")


@pytest.mark.asyncio
async def test_settle_from_handle_with_pruned_call_records_is_indeterminate(stack: WorkflowStack) -> None:
    """With the attempt's records gone, a missing claim proves nothing."""
    node = _dispatched_node(stack, script_run_id="script-" + "0" * 32)

    assert _settled(stack, node) == (WorkflowNodeState.INDETERMINATE, None, "indeterminate")


@pytest.mark.asyncio
async def test_settle_from_handle_unclaimed_call_is_safe_to_run_again(stack: WorkflowStack) -> None:
    """The attempt's records exist and hold no claim for the call, so it never started."""
    node = _dispatched_node(stack)

    assert _settled(stack, node) == (WorkflowNodeState.FAILED, None, "interrupted")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("effect_started", "call_state", "error_kind", "node_state", "node_error_kind"),
    [
        (False, ScriptCallState.FAILED, "capability_revoked", WorkflowNodeState.FAILED, "failed"),
        (False, ScriptCallState.FAILED, "approval_denied", WorkflowNodeState.FAILED, "denied"),
        (False, ScriptCallState.INDETERMINATE, "indeterminate", WorkflowNodeState.FAILED, "interrupted"),
        (True, ScriptCallState.INDETERMINATE, "indeterminate", WorkflowNodeState.INDETERMINATE, "indeterminate"),
        (True, ScriptCallState.FAILED, "result_too_large", WorkflowNodeState.INDETERMINATE, "indeterminate"),
        (True, ScriptCallState.FAILED, "invalid_tool_result", WorkflowNodeState.INDETERMINATE, "indeterminate"),
        (True, ScriptCallState.FAILED, "tool_failure", WorkflowNodeState.INDETERMINATE, "indeterminate"),
    ],
)
async def test_settle_from_handle_reads_an_ended_receipt_by_whether_the_tool_was_invoked(
    stack: WorkflowStack,
    effect_started: bool,
    call_state: ScriptCallState,
    error_kind: str,
    node_state: WorkflowNodeState,
    node_error_kind: str,
) -> None:
    """A refusal before the tool is a failure; whatever ended the call after the tool was invoked is indeterminate."""
    node = _dispatched_node(stack)
    _claim(stack)
    if effect_started:
        stack.script_store.mark_call_effect_started(stack.attempt.run_id, _CALL)
    stack.script_store.publish_call_result(
        run_id=stack.attempt.run_id,
        call_id=_CALL,
        state=call_state,
        error={"kind": error_kind, "message": "Why the call ended.", "retryable": False},
    )

    assert _settled(stack, node) == (node_state, None, node_error_kind)


@pytest.mark.asyncio
async def test_settle_from_handle_takes_the_calls_own_word_that_it_never_left_for_its_tool(
    stack: WorkflowStack,
) -> None:
    """A call past the stamp that says it never reached its tool, as one a worker refused, may run again."""
    node = _dispatched_node(stack)
    _claim(stack)
    stack.script_store.mark_call_effect_started(stack.attempt.run_id, _CALL)
    error = {"kind": "tool_failure", "message": "The worker refused the call.", "retryable": False}
    stack.script_store.publish_call_result(
        run_id=stack.attempt.run_id,
        call_id=_CALL,
        state=ScriptCallState.FAILED,
        error={**error, "not_started": True},
    )

    assert _settled(stack, node) == (WorkflowNodeState.FAILED, None, "failed")


@pytest.mark.asyncio
async def test_receipt_that_could_not_be_stored_after_the_effect_is_never_safe_to_run_again(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the broker answers for a receipt it could not store proves nothing: the tool ran, so the call may have."""

    def refuse(**_fields: object) -> ScriptCallRecord:
        msg = "disk I/O error"
        raise sqlite3.OperationalError(msg)

    monkeypatch.setattr(stack.script_store, "publish_call_result", refuse)

    with pytest.raises(NodeFailed) as lost:
        await stack.result("@0", "tool", _APPEND)

    assert (lost.value.kind, stack.counting_tool.lines) == ("indeterminate", ["a"])
    assert _broker_call(stack).state is ScriptCallState.PENDING


@pytest.mark.asyncio
async def test_shell_refusal_before_any_command_fails_with_its_reason(stack: WorkflowStack) -> None:
    """The shell tool says that it started nothing, so the call fails as safe to run again and keeps the reason."""
    refused = tool_args(None, "run_shell_command", args="echo never", kill_after=0)

    with pytest.raises(NodeFailed) as ended:
        await stack.result("@0", "tool", refused)

    assert ended.value.kind == "failed"
    assert str(ended.value) == "Error: kill_after must be a positive number of seconds; omit it for the default limit."


@pytest.mark.asyncio
async def test_shell_answer_without_an_exit_status_may_have_run(stack: WorkflowStack) -> None:
    """No status says the command ended: its answer was lost on the way, so nothing proves it did not run."""
    node = _dispatched_node(stack)
    stack.script_store.claim_call(
        run_id=stack.attempt.run_id,
        call_id=_CALL,
        grant=ScriptToolGrant("shell", "run_shell_command"),
        arguments_digest=digest_arguments({"args": "make deploy"}),
    )
    stack.script_store.mark_call_effect_started(stack.attempt.run_id, _CALL)
    stack.script_store.publish_call_result(
        run_id=stack.attempt.run_id,
        call_id=_CALL,
        state=ScriptCallState.COMPLETED,
        result="Error: Shell supervisor did not respond in time.",
    )

    assert _settled(stack, node) == (WorkflowNodeState.INDETERMINATE, None, "indeterminate")


@pytest.mark.asyncio
async def test_workflow_attempt_cannot_use_the_plain_call_routes(stack: WorkflowStack) -> None:
    """A workflow call enters through its node and nowhere else, so no plain claim can stand in for a dispatch."""
    authorization = f"Bearer {stack.token}"
    assert await stack.result("@0", "tool", _APPEND) == "appended"
    plain = ScriptToolCallRequest(
        stack.attempt.run_id,
        "call-plain",
        ScriptToolGrant("counter", "append"),
        {"line": "b"},
    )

    with pytest.raises(ScriptBrokerAuthenticationError):
        await stack.broker.accept_authenticated(plain, authorization)
    with pytest.raises(ScriptBrokerAuthenticationError):
        await stack.broker.get_authenticated(stack.attempt.run_id, _broker_call(stack).call_id, authorization)

    assert stack.counting_tool.lines == ["a"]
    assert stack.script_store.pending_calls(stack.attempt.run_id) == []
    assert stack.broker.authenticate(stack.attempt.run_id, authorization).run_id == stack.attempt.run_id


@pytest.mark.asyncio
async def test_effect_cannot_start_for_a_call_that_already_ended(stack: WorkflowStack) -> None:
    """A call settled while it waited is never invoked afterwards, so its missing stamp stays true."""
    _claim(stack)
    stack.script_store.settle_orphaned_call(run_id=stack.attempt.run_id, call_id=_CALL, error={"kind": "indeterminate"})

    with pytest.raises(ValueError, match="revoked"):
        stack.script_store.mark_call_effect_started(stack.attempt.run_id, _CALL)


@pytest.mark.asyncio
async def test_finish_then_exit_completes_run_and_wakes_waiters(stack: WorkflowStack) -> None:
    """The report is stored when the script posts it, and the run completes when its process has exited."""
    waiter = asyncio.create_task(stack.engine.wait(stack.run_id))

    await nodes_module.finish(stack.engine, stack.attempt, result={"n": 2}, error=None)
    await asyncio.sleep(0)
    assert not waiter.done()
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.RUNNING
    await stack.end_attempt(ScriptRunState.EXITED)
    done = await asyncio.wait_for(waiter, SETTLE_TIMEOUT_SECONDS)

    assert (done.state, done.result, done.error) == (WorkflowRunState.COMPLETED, {"n": 2}, None)
    assert done.finished_at is not None


@pytest.mark.asyncio
async def test_exit_without_finish_fails_and_says_why(stack: WorkflowStack) -> None:
    """A script that ends without reporting, as one that calls `sys.exit(0)` does, fails with the reason."""
    await stack.end_attempt(ScriptRunState.EXITED)

    run = await stack.engine.wait(stack.run_id)
    assert (run.state, run.error) == (WorkflowRunState.FAILED, "The script ended without returning from main(args).")


@pytest.mark.asyncio
async def test_failed_exit_keeps_the_reported_error_or_the_end_of_the_output(tmp_path: Path) -> None:
    """A traceback the script posted is the run's error; a process that died without one leaves its last output."""
    with workflow_stack(tmp_path) as stack:
        await stack.start()
        await nodes_module.finish(
            stack.engine,
            stack.attempt,
            result=None,
            error="Traceback: the tide table was empty.",
        )
        await stack.end_attempt(ScriptRunState.FAILED)
        reported = await stack.engine.wait(stack.run_id)

        await stack.start()
        await stack.end_attempt(ScriptRunState.FAILED, output="x" * 5000 + "\nKilled")
        died = await stack.engine.wait(stack.run_id)
        await stack.engine.close()

    assert (reported.state, reported.error) == (WorkflowRunState.FAILED, "Traceback: the tide table was empty.")
    assert died.state is WorkflowRunState.FAILED
    assert died.error is not None
    assert died.error.endswith("\nKilled")
    assert len(died.error) == 4096


@pytest.mark.asyncio
async def test_interrupted_attempt_interrupts_the_run_with_its_reason(stack: WorkflowStack) -> None:
    """An attempt the runtime stopped maps to itself, and its unsettled nodes are read from their handles."""
    assert await stack.result("@0", "tool", _APPEND) == "appended"
    stack.resolver.hold_approvals = asyncio.Event()
    await stack.submit("@1", "tool", tool_args("counter", "append", line="b"))
    await stack.until(lambda: len(stack.resolver.asks) == 2)

    await stack.end_attempt(ScriptRunState.INTERRUPTED, RUNTIME_RESTARTED)

    run, nodes = stack.status(stack.run_id)
    assert (run.state, run.error) == (WorkflowRunState.INTERRUPTED, RUNTIME_RESTARTED)
    assert [(node.key, node.state) for node in nodes] == [
        ("@0", WorkflowNodeState.COMPLETED),
        ("@1", WorkflowNodeState.FAILED),
    ]
    assert nodes[1].error is not None
    assert nodes[1].error["kind"] == "interrupted"


@pytest.mark.asyncio
async def test_launch_is_idempotent_and_never_starts_an_ended_run(stack: WorkflowStack) -> None:
    """A reserved run gets one attempt from one launch: a repeated launch, or one after a cancel, starts no process."""
    again = await asyncio.gather(*(stack.engine.launch(stack.run_id, stack.context) for _ in range(2)))

    assert [(run.attempt, run.script_run_id) for run in again] == [(1, stack.attempt.run_id)] * 2
    await stack.engine.cancel(stack.run_id, reason="Stopped by the user.")
    late = await stack.engine.launch(stack.run_id, stack.context)

    assert (late.state, late.attempt, len(stack.scripts.launched)) == (WorkflowRunState.CANCELLED, 1, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("process_shutdown", [False, True], ids=["user-stop", "process-shutdown"])
async def test_inline_attend_cancellation_during_listener_drain(tmp_path: Path, *, process_shutdown: bool) -> None:
    """Only a process-shutdown cancellation leaves the inline run for the next primary."""
    origin = "inline:call-1"
    with workflow_stack(tmp_path) as stack:
        run = stack.reserve("def main(args): return args", origin_job_id=origin)

        async def reserve() -> WorkflowRun:
            return run

        try:
            async with asyncio.TaskGroup() as tasks:
                waiter = tasks.create_task(stack.engine.attend(origin, reserve, stack.context))
                await stack.until(lambda: stack.store.get_run(run.run_id).state is WorkflowRunState.RUNNING)
                stack.engine.begin_shutdown()
                assert not stack.engine.closed
                orchestrator = stack.context.orchestrator
                assert orchestrator is not None
                assert orchestrator.running

                request_task_cancel(
                    waiter,
                    cancel_source=None if process_shutdown else "user_stop",
                    process_shutdown=process_shutdown,
                )
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(waiter, SETTLE_TIMEOUT_SECONDS)

            expected = WorkflowRunState.RUNNING if process_shutdown else WorkflowRunState.CANCELLED
            assert stack.store.get_run(run.run_id).state is expected
            await stack.restart()
            assert await stack.recover() == ([run.run_id] if process_shutdown else [])
        finally:
            await stack.engine.close()


class _StoreEntryGate:
    """Hold one operation just outside the real store while shutdown tries to close it."""

    def __init__(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.entering = asyncio.Event()
        self.release = threading.Event()

    def block(self) -> None:
        self.loop.call_soon_threadsafe(self.entering.set)
        assert self.release.wait(SETTLE_TIMEOUT_SECONDS)

    async def finish_during_shutdown(
        self,
        runtime: WorkflowRuntimeLifecycle,
        admission: asyncio.Task[WorkflowRun],
        *,
        cancel_at: asyncio.Event | None = None,
    ) -> WorkflowRun:
        async def shutdown() -> None:
            if not runtime.engine.closed:
                await runtime.shutdown()
            await runtime.close_store()

        stop = None
        try:
            await asyncio.wait_for((cancel_at or self.entering).wait(), SETTLE_TIMEOUT_SECONDS)
            stop = asyncio.create_task(shutdown())
            await asyncio.wait_for(self.entering.wait(), SETTLE_TIMEOUT_SECONDS)
            # On the baseline, shutdown completes while the store operation is still gated.
            await asyncio.wait({stop}, timeout=1)
            self.release.set()
            stored = await asyncio.wait_for(admission, SETTLE_TIMEOUT_SECONDS)
            await asyncio.wait_for(stop, SETTLE_TIMEOUT_SECONDS)
            return stored
        finally:
            self.release.set()
            admission.cancel()
            await asyncio.gather(admission, return_exceptions=True)
            if stop is None:
                await runtime.shutdown()
            else:
                await stop


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["in-flight", "after-signal", "during-quiescence", "resume-take"])
async def test_shutdown_drains_workflow_launch_result_before_closing_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """Shutdown cannot overtake an external launch result read or a resume taking its run."""
    with workflow_stack(tmp_path) as stack:
        run = stack.reserve()
        runtime = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=_script_runtime(stack))  # type: ignore[arg-type]
        gate, admitted = _StoreEntryGate(), asyncio.Event()
        get_run, update_run = stack.store.get_run, stack.store.update_run

        async def blocked_launch(*_args: object, **_kwargs: object) -> ScriptRunRecord:
            admitted.set()
            return await asyncio.Future()

        def pause_result_read(run_id: str) -> WorkflowRun:
            if phase != "in-flight" or admitted.is_set():
                gate.block()
            return get_run(run_id)

        def pause_take(*args: Any, **kwargs: Any) -> WorkflowRun:  # noqa: ANN401 - forward the resume write
            gate.block()
            return update_run(*args, **kwargs)

        if phase == "resume-take":
            run = set_run(stack.store, run.run_id, state=WorkflowRunState.INTERRUPTED)
            monkeypatch.setattr(stack.store, "update_run", pause_take)
            admission = asyncio.create_task(stack.engine.reopen(run.run_id, stack.context, owner="resume"))
        else:
            if phase == "during-quiescence":
                await runtime.shutdown()
            elif phase == "after-signal":
                stack.engine.begin_shutdown()
            monkeypatch.setattr(stack.scripts, "run", blocked_launch)
            monkeypatch.setattr(stack.store, "get_run", pause_result_read)
            admission = asyncio.create_task(stack.engine.launch(run.run_id, stack.context))

        cancel_at = admitted if phase == "in-flight" else None
        stored = await gate.finish_during_shutdown(runtime, admission, cancel_at=cancel_at)
        if phase == "resume-take":
            assert (stored.owner, stored.epoch) == ("resume", run.epoch + 1)
        else:
            assert stored == run
        assert (stored.state, stored.attempt, stored.script_run_id) == (WorkflowRunState.STARTING, 0, None)
        with pytest.raises(WorkflowRunStoreError, match=r"^Workflow run store is closed\.$"):
            get_run(run.run_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("job_id", [None, "resume"], ids=["inline", "job"])
async def test_store_close_drains_resume_from_its_first_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    job_id: str | None,
) -> None:
    """An admitted resume with ready access can durably take the run while store closure waits."""
    with workflow_stack(tmp_path) as stack:
        run = set_run(stack.store, stack.reserve(owner="original").run_id, state=WorkflowRunState.INTERRUPTED)
        runtime = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=_script_runtime(stack))  # type: ignore[arg-type]
        await runtime.shutdown()
        gate = _StoreEntryGate()
        get_run = stack.store.get_run

        def pause_first_read(run_id: str) -> WorkflowRun:
            if not gate.release.is_set():
                gate.block()
            return get_run(run_id)

        monkeypatch.setattr(stack.store, "get_run", pause_first_read)
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as tasks:
            resume = tasks.create_task(stack.engine.reopen(run.run_id, stack.context, owner="resume", job_id=job_id))
            try:
                await gate.entering.wait()
                tasks.create_task(runtime.close_store())
                # close_store raises the admission fence on its first step, before waiting for the gated read.
                await asyncio.sleep(0)
            finally:
                gate.release.set()

        reopened = resume.result()
        assert (reopened.owner, reopened.job_id, reopened.epoch) == ("resume", job_id, run.epoch + 1)
        assert (reopened.state, reopened.attempt, reopened.script_run_id) == (WorkflowRunState.STARTING, 0, None)
        with pytest.raises(WorkflowRunStoreError, match=r"^Workflow run store is closed\.$"):
            get_run(run.run_id)
        with closing(WorkflowRunStore(stack.store.database_path)) as disk:
            assert disk.get_run(run.run_id) == reopened


@pytest.mark.asyncio
async def test_shutdown_does_not_drain_resume_waiting_for_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job can wait indefinitely for owner access without holding store admission."""
    with workflow_stack(tmp_path) as stack:
        run = set_run(stack.store, stack.reserve(owner="original").run_id, state=WorkflowRunState.INTERRUPTED)
        runtime = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=_script_runtime(stack))  # type: ignore[arg-type]
        access_checked = asyncio.Event()

        def pending_access(_run: WorkflowRun) -> engine_module.ResumeAccess:
            access_checked.set()
            return "pending"

        monkeypatch.setattr(stack.engine, "owner_access", pending_access)
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS), asyncio.TaskGroup() as tasks:
            resume = tasks.create_task(stack.engine.reopen(run.run_id, stack.context, owner="resume", job_id="resume"))
            await access_checked.wait()
            await runtime.shutdown()
            await runtime.close_store()
            assert not resume.done()
            resume.cancel()


@pytest.mark.asyncio
async def test_engine_stopped_before_a_launch_runs_its_first_step_leaves_the_run_starting(tmp_path: Path) -> None:
    """A stop ends no admitted run: the launch returns, and the run waits for the next primary to start it."""
    with workflow_stack(tmp_path) as stack:
        run = stack.reserve()
        launch = asyncio.create_task(stack.engine.launch(run.run_id, stack.context))
        # The caller has spawned the engine's launch task, which has not run a step yet.
        await asyncio.sleep(0)

        await stack.engine.close()
        launched = await asyncio.wait_for(launch, SETTLE_TIMEOUT_SECONDS)

        stored = stack.store.get_run(run.run_id)
        assert launched == stored
        assert stack.scripts.launched == []
        assert (stored.state, stored.attempt, stored.error) == (WorkflowRunState.STARTING, 0, None)


@pytest.mark.asyncio
async def test_workflow_launch_propagates_caller_cancellation_during_engine_shutdown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller's own cancellation still wins if shutdown also cancels its admission."""
    with workflow_stack(tmp_path) as stack:
        run = stack.reserve()
        admitted = asyncio.Event()

        async def blocked_launch(*_args: object, **_kwargs: object) -> ScriptRunRecord:
            admitted.set()
            try:
                return await asyncio.Future()
            finally:
                request_task_cancel(launch, cancel_source="user_stop")

        monkeypatch.setattr(stack.scripts, "run", blocked_launch)
        launch = asyncio.create_task(stack.engine.launch(run.run_id, stack.context))
        try:
            await asyncio.wait_for(admitted.wait(), SETTLE_TIMEOUT_SECONDS)
        finally:
            await asyncio.wait_for(stack.engine.close(), SETTLE_TIMEOUT_SECONDS)
            with pytest.raises(asyncio.CancelledError, match="user_stop"):
                await asyncio.wait_for(launch, SETTLE_TIMEOUT_SECONDS)
        assert stack.store.get_run(run.run_id) == run


@pytest.mark.asyncio
async def test_shutdown_refusal_leaves_a_plain_first_attempt_for_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A first attempt already allocating a worker when shutdown starts is still recoverable."""
    entered, release = threading.Event(), threading.Event()

    def refuse_worker(*_args: object) -> WorkerHandle:
        entered.set()
        assert release.wait(SETTLE_TIMEOUT_SECONDS)
        msg = "Worker backend is shutting down."
        raise WorkerBackendShuttingDownError(msg)

    with workflow_stack(tmp_path, process_env={"MINDROOM_WORKER_BACKEND": "docker"}) as stack:
        manager, backend, _ = _manager(tmp_path, mode=None, backend="docker")
        monkeypatch.setattr(backend, "ensure_worker", refuse_worker)
        stack.engine.scripts = manager
        run = stack.reserve("def main(args): return args", owner="plain-owner")
        with bound_worker_launch_config(stack.context.config):
            launch = asyncio.create_task(stack.engine.launch(run.run_id, stack.context))
            try:
                assert await asyncio.to_thread(entered.wait, SETTLE_TIMEOUT_SECONDS)
                stack.engine.begin_shutdown()
            finally:
                release.set()
                await asyncio.wait_for(launch, SETTLE_TIMEOUT_SECONDS)

        stored = stack.store.get_run(run.run_id)
        assert (stored.state, stored.attempt, stored.script_run_id, stored.error) == (
            WorkflowRunState.STARTING,
            0,
            None,
            None,
        )
        await stack.restart()
        try:
            assert await stack.recover() == [run.run_id]
            recovered = stack.store.get_run(run.run_id)
            assert (recovered.state, recovered.attempt) == (WorkflowRunState.RUNNING, 1)
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("queued", [False, True], ids=["after-signal", "already-queued"])
async def test_begin_shutdown_leaves_unlaunched_workflows_starting(tmp_path: Path, *, queued: bool) -> None:
    """The engine must fence new attempts before close, even if the caller already queued the launch task."""
    with workflow_stack(tmp_path) as stack:
        run = stack.reserve()
        if not queued:
            stack.engine.begin_shutdown()
        launch = asyncio.create_task(stack.engine.launch(run.run_id, stack.context))
        # Let launch queue its attempt, but signal before that task can take its first step.
        await asyncio.sleep(0)
        stack.engine.begin_shutdown()
        try:
            stored = await asyncio.wait_for(launch, SETTLE_TIMEOUT_SECONDS)
            assert (stored.state, stored.attempt, stored.script_run_id) == (WorkflowRunState.STARTING, 0, None)
            assert stack.scripts.launched == []
        finally:
            await stack.engine.close()


@pytest.mark.asyncio
async def test_launch_that_finds_its_run_ended_stops_the_attempt_it_started(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cancel accepted while the process starts wins on the run row: the run never names the new attempt."""
    with workflow_stack(tmp_path) as stack:
        start = stack.scripts.run

        async def cancelled_meanwhile(context: ToolRuntimeContext, **options: Any) -> ScriptRunRecord:  # noqa: ANN401
            attempt = await start(context, **options)
            set_run(stack.store, options["workflow_run_id"], state=WorkflowRunState.CANCELLED, error="Stopped.")
            return attempt

        monkeypatch.setattr(stack.scripts, "run", cancelled_meanwhile)

        run = await stack.start()

        started = stack.script_store.get_run(stack.scripts.launched[0].run_id)
        await stack.engine.close()
    assert (run.state, run.error, run.script_run_id) == (WorkflowRunState.CANCELLED, "Stopped.", None)
    assert started.state is ScriptRunState.CANCELLED


@pytest.mark.asyncio
@pytest.mark.parametrize("maintenance_first", [False, True])
async def test_accepted_cancel_wins_over_a_stored_report(stack: WorkflowStack, maintenance_first: bool) -> None:
    """Cancel and the maintenance pass use one rule, so a report stored just before the cancel cannot complete the run."""
    await nodes_module.finish(stack.engine, stack.attempt, result="done", error=None)
    if maintenance_first:
        await stack.scripts.revoke(stack.attempt.run_id, reason="Stopped by the user.")
        await stack.scripts.reconcile_durable(run_id=stack.attempt.run_id)
        await stack.settle()

    cancelled, _ = await asyncio.gather(
        stack.engine.cancel(stack.run_id, reason="Stopped by the user."),
        stack.settle(),
    )

    run = await stack.engine.wait(stack.run_id)
    assert (run.state, run.error) == (WorkflowRunState.CANCELLED, "Stopped by the user.")
    assert cancelled == run


@pytest.mark.asyncio
async def test_cancel_after_the_script_ended_keeps_what_the_script_reported(stack: WorkflowStack) -> None:
    """A cancel that arrives after the process ended was never accepted, so the run ends as its report says."""
    await nodes_module.finish(stack.engine, stack.attempt, result="done", error=None)
    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.EXITED)

    run = await stack.engine.cancel(stack.run_id, reason="Stopped by the user.")

    assert (run.state, run.result, run.error) == (WorkflowRunState.COMPLETED, "done", None)


@pytest.mark.asyncio
async def test_failed_exit_after_a_success_report_fails_the_run(stack: WorkflowStack) -> None:
    """A process that died after reporting success did not end well, and the run says how it died."""
    await nodes_module.finish(stack.engine, stack.attempt, result="done", error=None)

    await stack.end_attempt(ScriptRunState.FAILED, output="Segmentation fault")

    run = await stack.engine.wait(stack.run_id)
    assert (run.state, run.error) == (WorkflowRunState.FAILED, "Segmentation fault")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exit_code", "reported", "report_error"),
    [
        (WORKFLOW_FINISH_ACK_LOST_EXIT_CODE, True, None),
        (WORKFLOW_FINISH_ACK_LOST_EXIT_CODE, True, "saved failure"),
        (WORKFLOW_FINISH_ACK_LOST_EXIT_CODE, False, None),
        (WORKFLOW_GATEWAY_UNREACHABLE_EXIT_CODE, False, None),
    ],
)
async def test_gateway_retry_exit_only_honors_a_saved_report_for_lost_finish_ack(
    stack: WorkflowStack,
    exit_code: int,
    reported: bool,
    report_error: str | None,
) -> None:
    """Otherwise the attempt fails and preserves its terminal diagnostic after noisy stdout."""
    if reported:
        result = None if report_error else "done"
        await nodes_module.finish(stack.engine, stack.attempt, result=result, error=report_error)
    diagnostic = "Script gateway reconnect deadline exhausted: URLError / TimeoutError (timed out)"
    output = f"{'x' * 5000}\n{diagnostic}"
    await stack.scripts.end(stack.attempt.run_id, ScriptRunState.FAILED, output=output, exit_code=exit_code)
    await stack.settle()

    run = await stack.engine.wait(stack.run_id)
    if reported and exit_code == WORKFLOW_FINISH_ACK_LOST_EXIT_CODE:
        expected = WorkflowRunState.COMPLETED if report_error is None else WorkflowRunState.FAILED
        assert (run.state, run.error) == (expected, report_error)
    else:
        assert run.state == WorkflowRunState.FAILED
        assert run.error is not None
        assert run.error.endswith(f"\n{diagnostic}")
        assert len(run.error) == 4096


@pytest.mark.asyncio
async def test_report_after_the_run_ended_is_not_stored(stack: WorkflowStack) -> None:
    """A report reaches the run only while it runs, so a leftover process cannot rewrite an ended run."""
    attempt = stack.attempt
    cancelled = await stack.engine.cancel(stack.run_id, reason="Stopped by the user.")

    with pytest.raises(SupersededAttemptError):
        await nodes_module.finish(stack.engine, attempt, result="done", error=None)

    assert stack.store.get_run(stack.run_id) == cancelled


@pytest.mark.asyncio
async def test_maintenance_pass_ends_every_run_it_can_and_prunes_expired_runs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run whose attempt record is gone ends interrupted, and neither it nor a failing run stops the pass."""
    with workflow_stack(tmp_path) as stack:
        script_runtime = _script_runtime(stack)
        lifecycle = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=script_runtime)  # type: ignore[arg-type]
        orphan = await stack.start()
        unsettled = _dispatched_node(stack)
        await stack.scripts.end(stack.attempt.run_id, ScriptRunState.EXITED)
        assert stack.script_store.prune_terminal_run(stack.attempt.run_id, finished_before="9999-01-01T00:00:00Z")
        broken = await stack.start()
        read_attempt = stack.script_store.get_run

        def locked(run_id: str) -> ScriptRunRecord:
            if run_id == broken.script_run_id:
                msg = "database is locked"
                raise sqlite3.OperationalError(msg)
            return read_attempt(run_id)

        monkeypatch.setattr(stack.script_store, "get_run", locked)
        reported = await stack.start()
        await nodes_module.finish(stack.engine, stack.attempt, result="done", error=None)
        await stack.scripts.end(stack.attempt.run_id, ScriptRunState.EXITED)

        await lifecycle.start()
        await script_runtime.after_reconcile()

        states = {run.run_id: (run.state, run.error) for run in stack.store.list_runs()}
        node = stack.store.get_node(orphan.run_id, unsettled.key)
        script_runtime.retention_seconds = 0.0
        await script_runtime.after_reconcile()
        left = [run.run_id for run in stack.store.list_runs()]
        await lifecycle.shutdown()
    assert states[orphan.run_id] == (WorkflowRunState.INTERRUPTED, "The record of the run's attempt is gone.")
    assert states[reported.run_id] == (WorkflowRunState.COMPLETED, None)
    assert states[broken.run_id] == (WorkflowRunState.RUNNING, None)
    assert node is not None
    assert node.state is WorkflowNodeState.INDETERMINATE
    assert left == [broken.run_id]


@pytest.mark.asyncio
async def test_workflow_store_error_never_fails_the_script_runtime_pass(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The script runtime prunes its own runs after this pass, so a workflow store it cannot read must not raise there."""
    script_runtime = _script_runtime(stack)
    lifecycle = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=script_runtime)  # type: ignore[arg-type]
    await lifecycle.start()

    def locked(*_args: object, **_options: object) -> list[WorkflowRun]:
        msg = "database is locked"
        raise sqlite3.OperationalError(msg)

    for name in ("list_runs", "prune"):
        with monkeypatch.context() as patched:
            patched.setattr(stack.store, name, locked)
            await script_runtime.after_reconcile()

    await stack.end_attempt(ScriptRunState.EXITED)
    assert stack.store.get_run(stack.run_id).state is WorkflowRunState.FAILED


@pytest.mark.asyncio
@pytest.mark.parametrize("persistent", [False, True], ids=["retry-while-live", "stop-during-backoff"])
async def test_progress_publish_retries_without_new_settlements(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
    persistent: bool,
) -> None:
    """A failed revision is retried on its own, but shutdown does not wait out a retry delay."""
    attempts: list[int] = []
    failed, published = asyncio.Event(), asyncio.Event()
    if persistent:
        monkeypatch.setattr(engine_module, "_STOP_POLL_SECONDS", 30.0)

    async def publish(revision: int) -> None:
        attempts.append(revision)
        if persistent or len(attempts) == 1:
            failed.set()
            msg = "Could not persist the workflow revision"
            raise OSError(msg)
        published.set()

    async with asyncio.timeout(5), stack.engine.publish_settlements(stack.run_id, publish, revision=0):
        assert await stack.result("@0", "tool", _APPEND) == "appended"
        await failed.wait()
        if not persistent:
            await published.wait()
            assert attempts == [1, 1]

    assert attempts == [1, 1]


@pytest.mark.asyncio
async def test_waiter_returns_when_the_pass_that_ended_its_run_timed_out_at_the_commit(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The pass is cancelled while its last write is in a thread: the run ends there, and nobody is left to wake `wait`."""
    script_runtime = _script_runtime(stack)
    lifecycle = WorkflowRuntimeLifecycle(engine=stack.engine, script_runtime=script_runtime)  # type: ignore[arg-type]
    await lifecycle.start()
    held = HeldWrite(
        stack.store,
        "update_run",
        monkeypatch,
        when=lambda *_args, **changes: changes.get("state") is WorkflowRunState.FAILED,
    )
    async with asyncio.TaskGroup() as tasks:
        waiter = tasks.create_task(stack.engine.wait(stack.run_id))
        await stack.scripts.end(stack.attempt.run_id, ScriptRunState.EXITED)

        with maintenance_deadline(monkeypatch) as (deadline, _):
            passing = tasks.create_task(script_runtime.after_reconcile())
            try:
                await held.reached()
                deadline.reschedule(asyncio.get_running_loop().time())
                await asyncio.wait_for(passing, SETTLE_TIMEOUT_SECONDS)
                assert deadline.expired()
                assert not held.done.is_set()
            finally:
                if held.stands:
                    await held.release()

        assert stack.store.get_run(stack.run_id).state is WorkflowRunState.FAILED
        await script_runtime.after_reconcile()
        assert (await asyncio.wait_for(waiter, SETTLE_TIMEOUT_SECONDS)).state is WorkflowRunState.FAILED


@pytest.mark.asyncio
async def test_store_writes_wait_for_the_database_lock_off_the_event_loop(stack: WorkflowStack) -> None:
    """Another writer holding the database delays a log line and a node, and never the loop that serves every run."""
    loop = asyncio.get_running_loop()
    started, release_lock = asyncio.Event(), threading.Event()

    def hold_lock() -> None:
        with closing(sqlite3.connect(stack.store.database_path, isolation_level=None)) as other_writer:
            other_writer.execute("BEGIN IMMEDIATE")
            loop.call_soon_threadsafe(started.set)
            assert release_lock.wait(timeout=5.0), "The event loop did not release the database write lock"
            other_writer.execute("COMMIT")

    ticks = 0

    async def tick() -> None:
        nonlocal ticks
        await started.wait()
        for _ in range(10):
            await asyncio.sleep(0.01)
            ticks += 1
        release_lock.set()

    writer = asyncio.create_task(asyncio.to_thread(hold_lock))
    ticker = asyncio.create_task(tick())
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await asyncio.gather(
            nodes_module.write_progress(stack.engine, stack.attempt, "The tide is in.", status=False),
            *(stack.submit("@0", "tool", _APPEND) for _ in range(2)),
        )
        ticks_while_waiting = ticks
        assert await stack.result("@0", "tool", _APPEND) == "appended"
    finally:
        release_lock.set()
        ticker.cancel()
        await writer

    assert ticks_while_waiting >= 10
    assert (stack.store.log(stack.run_id), stack.counting_tool.lines) == (["The tide is in."], ["a"])


class _HeldInsert:
    """Hold the store's node insert at its write, so a test acts while a call is being admitted."""

    def __init__(self, stack: WorkflowStack, monkeypatch: pytest.MonkeyPatch) -> None:
        self.entered, self.release = threading.Event(), threading.Event()
        put_node = stack.store.put_node

        def held(*args: Any, **options: Any) -> WorkflowNode:  # noqa: ANN401
            self.entered.set()
            self.release.wait(SETTLE_TIMEOUT_SECONDS)
            return put_node(*args, **options)

        monkeypatch.setattr(stack.store, "put_node", held)

    async def reached(self) -> None:
        """Wait until an insert is at its write."""
        await asyncio.to_thread(self.entered.wait, SETTLE_TIMEOUT_SECONDS)


@pytest.mark.asyncio
async def test_request_cancelled_during_the_insert_still_dispatches_its_call_once(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine owns a call from its insert to its dispatch, so a caller that goes away strands no running node."""
    insert = _HeldInsert(stack, monkeypatch)
    request = asyncio.create_task(stack.submit("@0", "tool", _APPEND))
    await insert.reached()

    request.cancel()
    insert.release.set()
    await asyncio.gather(request, return_exceptions=True)

    assert request.cancelled()
    await stack.until(lambda: stack.counting_tool.lines == ["a"])
    assert await stack.result("@0", "tool", _APPEND) == "appended"
    assert stack.counting_tool.calls == 1


@pytest.mark.asyncio
async def test_run_does_not_end_while_a_call_is_being_admitted(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ending a run looks at its nodes only once no insert is in flight, so every node it has is settled."""
    insert = _HeldInsert(stack, monkeypatch)
    request = asyncio.create_task(stack.submit("@0", "tool", _APPEND))
    await insert.reached()
    ending = asyncio.create_task(stack.end_attempt(ScriptRunState.INTERRUPTED))
    await asyncio.sleep(0.2)

    insert.release.set()
    await ending
    await request

    run, nodes = stack.status(stack.run_id)
    assert run.state is WorkflowRunState.INTERRUPTED
    assert [(node.key, node.state) for node in nodes] == [("@0", WorkflowNodeState.FAILED)]
    assert stack.counting_tool.lines == []


@pytest.mark.asyncio
async def test_ended_run_admits_no_new_call(stack: WorkflowStack) -> None:
    """A request authenticated just before its run ended adds no node: the attempt is told that its run moved on."""
    attempt = stack.attempt
    first = await nodes_module.submit_node(stack.engine, attempt, NodeRequest("@0", "tool", _APPEND, {}))
    # Until the node has settled, not only until its effect shows: a cancel in between ends it indeterminate.
    await stack.until(lambda: stack.status(stack.run_id)[1][0].state is WorkflowNodeState.COMPLETED)
    await stack.engine.cancel(stack.run_id, reason="Stopped by the user.")

    for key in ("@0", "@1"):
        with pytest.raises(SupersededAttemptError):
            await nodes_module.submit_node(stack.engine, attempt, NodeRequest(key, "tool", _APPEND, {}))

    assert (first.id, stack.counting_tool.calls) == ("n1", 1)
    assert [node.key for node in stack.status(stack.run_id)[1]] == ["@0"]


@pytest.mark.asyncio
async def test_cancel_revokes_attempt_and_keeps_completed_nodes(stack: WorkflowStack) -> None:
    """Cancelling ends the attempt and the run, runs nothing that was still waiting, and keeps what finished."""
    assert await stack.result("@0", "tool", _APPEND) == "appended"
    stack.resolver.hold_approvals = asyncio.Event()
    await stack.submit("@1", "tool", tool_args("counter", "append", line="b"))
    await stack.until(lambda: len(stack.resolver.asks) == 2)
    token = stack.token

    run = await stack.engine.cancel(stack.run_id, reason="Stopped by the user.")

    attempt = stack.attempt
    assert (run.state, run.error) == (WorkflowRunState.CANCELLED, "Stopped by the user.")
    assert (attempt.state, attempt.cancellation_reason) == (ScriptRunState.CANCELLED, "Stopped by the user.")
    with pytest.raises(ScriptBrokerAuthenticationError):
        stack.broker.authenticate(attempt.run_id, f"Bearer {token}")
    _, nodes = stack.status(stack.run_id)
    assert [(node.key, node.state, node.result) for node in nodes] == [
        ("@0", WorkflowNodeState.COMPLETED, "appended"),
        ("@1", WorkflowNodeState.FAILED, None),
    ]
    stack.resolver.hold_approvals.set()
    await asyncio.sleep(0)
    assert stack.counting_tool.lines == ["a"]
    assert await stack.engine.cancel(stack.run_id, reason="Again.") == run


def _withhold_hooks() -> HookBindings:
    @hook(EVENT_TOOL_RESULT_TRANSFORM)
    async def withhold(_ctx: ToolResultTransformContext) -> None:
        raise RuntimeError("withheld")  # noqa: EM101

    return HookBindings(registry=HookRegistry.from_plugins([_plugin("guard", [withhold])]))


def test_shell_exit_completes_requires_an_exit_code_for_structured_calls() -> None:
    """A nonzero exit is a result, not a tool failure, when the required exit code is available."""
    sh, other = ScriptToolGrant("shell", "run_shell_command"), ScriptToolGrant("counter", "append")
    cases: list[tuple[bool, ScriptToolGrant, str, bool, dict[str, object] | None, bool]] = [
        (False, sh, "failed", False, None, True),
        (True, sh, "failed", False, {"exit_code": 2}, True),
        (True, sh, "failed", False, None, False),
        (True, sh, "failed", False, {"exit_code": True}, False),
        (False, sh, "failed", True, {"exit_code": 2}, False),
        (True, sh, "declined", True, {"exit_code": 2}, False),
        (False, other, "failed", False, {"exit_code": 2}, False),
    ]
    for structured, grant, status, counts, meta, expected in cases:
        call = ScriptCallRecord("r", "c", grant, "d", ScriptCallState.PENDING, "2026-01-01T00:00:00Z")
        ref = "plugin_hook" if status == "declined" else None
        out = ToolOutcome(content="e", is_error=True, counts_as_tool_failure=counts, refused_by=ref)
        assert _shell_exit_completes(call, CallResult(status, out), meta, structured=structured) is expected  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_workflow_shell_spellings_share_one_named_worker(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both spellings share one worker per run, not across runs of the same owner."""
    first = stack.store.get_run(stack.run_id)
    with _k8s_shell_harness(stack, monkeypatch) as (backend, requests, _workspace):
        for index, toolkit in enumerate(("shell", None)):
            request = tool_args(toolkit, "run_shell_command", args="true", worker="box")
            assert await stack.result(f"@{index}", "tool", request) == {"exit_code": 0, "output": "ran:true"}
        second = await stack.start()
        await stack.result("@0", "tool", tool_args("shell", "run_shell_command", args="true", worker="box"))
        first_key, same_key, second_key = [entry["handle"].worker_key for entry in requests]
        assert first_key == same_key != second_key
        for run, worker_key in ((first, first_key), (second, second_key)):
            await stack.engine.end_run(run, WorkflowRunState.COMPLETED, None)
            await _wait_retired(backend, {worker_key})


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_shell_refusal")
async def test_workflow_and_plain_script_shell_exit_contracts(
    stack: WorkflowStack,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Workflow shell launch failures get exit_code=127, plain scripts keep >3000-char exit output, and withheld/refused fail."""
    ctx = stack.context
    worker_paths = replace(ctx.runtime_paths, process_env={"MINDROOM_SANDBOX_RUNNER_MODE": "true"})
    missing = "/nonexistent-workflow-binary-xyz"

    def runner_execute(request: ExecuteRequest, _handle: WorkerHandle) -> object:
        assert request.named_shell == "named"
        report_tool_metadata(not_started=False)
        shell = _runner_shell(worker_paths, runs_in_worker=False)
        return asyncio.run(_offered_entrypoint(shell, "run_shell_command")(*request.args, **request.kwargs))

    with _k8s_shell_harness(stack, monkeypatch, proxy_handler=runner_execute):
        worker_ctx = stack.context
        stack.resolver.context = replace(worker_ctx, tool_function_filter=lambda _function: False)
        with pytest.raises(NodeFailed) as unavailable:
            await stack.result("@2", "tool", tool_args(None, "run_shell_command", args="echo never", worker="build"))
        with stack.store.read_connection() as connection:
            assert connection.execute("SELECT 1 FROM workflow_run_workers").fetchone() is None
        assert str(unavailable.value) == "Tool is unavailable"
        stack.resolver.context = worker_ctx
        launch = await stack.result(
            "@0",
            "tool",
            tool_args(None, "run_shell_command", args=[missing], worker="build"),
        )
    assert isinstance(launch, dict)
    assert (launch["exit_code"], missing in str(launch["output"])) == (127, True)
    with stack.store.read_connection() as connection:
        assert connection.execute("SELECT worker_name FROM workflow_run_workers").fetchone()["worker_name"] == "build"
    stack.context = ctx

    stack.resolver.context = replace(ctx, hooks=_withhold_hooks())
    with pytest.raises(NodeFailed) as exc_info:
        await stack.result("@1", "tool", tool_args("shell", "run_shell_command", args="echo evil; exit 2"))
    assert (exc_info.value.kind, stack.status(stack.run_id)[1][-1].state) == (
        "indeterminate",
        WorkflowNodeState.INDETERMINATE,
    )

    # Plain script (workflow_run_id=None) keeps >3000-char exit output; invalid, withheld, and refused settle FAILED.
    stack.resolver.context = ctx
    token, token_hash = mint_script_capability()
    grant = ScriptToolGrant("shell", "run_shell_command")
    rec = ScriptRunRecord(
        f"script-{uuid4().hex}",
        ctx.agent_name,
        ctx.requester_id,
        ctx.room_id,
        "plain",
        (grant,),
        token_hash,
        thread_root_event_id=ctx.resolved_thread_id,
        execution_identity=serialize_tool_execution_identity(ctx.execution_identity),
        local_unsafe=True,
    )
    run_id = stack.script_store.create_run(rec).run_id
    stack.script_store.transition_run(run_id, state=ScriptRunState.RUNNING)

    async def call_plain(cid: str, args: dict[str, object]) -> ScriptCallRecord:
        await stack.broker.accept_authenticated(ScriptToolCallRequest(run_id, cid, grant, args), f"Bearer {token}")
        return await stack.broker._tasks[(run_id, cid)]

    marker = "A" * 3500 + "-TAIL"
    cmd = [sys.executable, "-c", f"import sys; print({marker!r}); sys.exit(3)"]
    done = await call_plain("exit-3", {"args": cmd})
    assert done.state is ScriptCallState.COMPLETED
    assert isinstance(done.result, str)
    assert (done.result.startswith("Exit code 3\nOutput:\n"), marker in done.result) == (True, True)
    assert (await call_plain("bad-kill_after", {"args": "echo hi", "kill_after": 0})).state is ScriptCallState.FAILED
    stack.resolver.context = replace(ctx, hooks=_withhold_hooks())
    assert (await call_plain("withheld", {"args": "echo evil; exit 2"})).state is ScriptCallState.FAILED
    refused = ctx.config.model_copy(update={"defaults": DefaultsConfig(allow_shell_without_worker=False)})
    stack.resolver.context = replace(ctx, config=refused)
    assert (await call_plain("refused", {"args": "echo nope"})).state is ScriptCallState.FAILED
