"""Inline Python follows the foreground shell lifecycle and worker isolation rules."""

from __future__ import annotations

import asyncio
import threading
import venv
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from mindroom import workflow
from mindroom.agent_cli.shell_access import agent_cli_shell_env, minimal_shell_problems
from mindroom.agent_cli.shell_contract import AGENT_CLI_TOKEN_ENV, AgentCliShellEnv, bound_agent_cli_shell_env
from mindroom.api import sandbox_runner
from mindroom.config.models import BackgroundToolJobsConfig
from mindroom.runtime_env_policy import SANDBOX_RUNTIME_ENV_BY_KEY
from mindroom.runtime_state import get_api_server_address
from mindroom.tool_jobs.resources import execution_resources
from mindroom.tool_system import sandbox_proxy
from mindroom.tool_system.output_files import ToolOutputFilePolicy, with_output_files
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.tool_environment import ToolEnvironment, collected_tool_environment
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, agent_workspace_root_path
from mindroom.tools import code_execution as code_execution_module
from mindroom.tools.code_execution import code_execution_tools
from mindroom.workers.named import NamedWorkerError, named_worker_owner
from mindroom.workers.protocol import CallEnvironment
from mindroom.workers.runtime import idle_worker_cleanup_owner
from tests.api.sandbox_runner_support import execute_call
from tests.conftest import test_runtime_paths
from tests.minimal_agent_fixtures import ScriptedProvider
from tests.test_agent_cli_shell_access import running_api  # noqa: F401 - pytest fixture
from tests.test_agent_cli_standard_mode import _helper_runtime, _respond, _tool_outputs
from tests.test_k8s_sandbox_subagents_and_workflows import _K8S_ENV, _NORMAL_KEY, _config, _identity, _paths

if TYPE_CHECKING:
    from pathlib import Path

    from mindroom.agent_cli.session import TurnToolRegistry


@pytest.mark.asyncio
@pytest.mark.parametrize("fresh_worker", [False, True], ids=["installed", "fresh-worker"])
async def test_run_code_prints_expression_and_loads_workspace_modules(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fresh_worker: bool,
) -> None:
    """Bootstrap the SDK even in a worker venv with no MindRoom install, and never from the workspace."""
    if fresh_worker:
        worker_venv = tmp_path / "worker-venv"
        await asyncio.to_thread(venv.create, worker_venv)
        monkeypatch.setattr(code_execution_module, "sys", SimpleNamespace(executable=str(worker_venv / "bin/python")))
    (tmp_path / "local_helper.py").write_text("value = 6\n")
    (tmp_path / "mindroom").mkdir()
    (tmp_path / "mindroom" / "__init__.py").write_text("raise AssertionError('shadowed')\n")
    toolkit = code_execution_tools()(
        tmp_path,
        extra_env_passthrough="PYTHONPATH",
        allow_without_worker=True,
        runtime_paths=replace(test_runtime_paths(tmp_path), process_env={"PYTHONPATH": str(tmp_path)}),
    )
    code = """\
import os
from mindroom.workflow import tool as sdk_tool
from local_helper import value
assert "PYTHONPATH" not in os.environ
assert sdk_tool is tool
print("stdout", end="")
{"✓": value}
"""
    assert await toolkit.run_code(code) == 'stdout\n{"✓": 6}'
    assert await toolkit.run_code('print("once")') == "once"
    assert await toolkit.run_code('{"not JSON"}') == "{'not JSON'}"
    assert await toolkit.run_code("raise SystemExit(0)") == ""
    for code, expected in (
        ("if:", "SyntaxError"),
        ("1 / 0", "ZeroDivisionError"),
        ("raise SystemExit(3)", "Exit code 3"),
    ):
        failure = await toolkit.run_code(code)
        assert isinstance(failure, ToolOutcome)
        assert failure.is_error
        assert not failure.counts_as_tool_failure
        assert expected in failure.content
        assert "ptc_runner.py" not in failure.content
        if "Error" in expected:
            assert "<run_code>" in failure.content
            assert code in failure.content


@pytest.mark.asyncio
async def test_run_code_keeps_stdout_written_before_timeout(tmp_path: Path) -> None:
    """The timeout result captures stdout without relying on a normal interpreter exit to flush it."""
    toolkit = code_execution_tools()(tmp_path, runtime_paths=test_runtime_paths(tmp_path), allow_without_worker=True)
    result = await toolkit.run_code('from time import sleep\nprint("before timeout")\nsleep(30)', timeout=1)
    assert isinstance(result, ToolOutcome)
    assert result.is_error
    assert "Stopped after 1s" in result.content
    assert "before timeout" in result.content


@pytest.mark.asyncio
async def test_run_code_can_pickle_snippet_defined_dataclasses(tmp_path: Path) -> None:
    """Pickle and type hints resolve snippet class names in the real __main__ module."""
    toolkit = code_execution_tools()(tmp_path, runtime_paths=test_runtime_paths(tmp_path), allow_without_worker=True)
    code = """\
from __future__ import annotations
from dataclasses import dataclass
from pickle import dumps, loads
from typing import get_type_hints

@dataclass
class Item:
    name: str
    parent: Item | None = None

item = Item("child", Item("parent"))
assert get_type_hints(Item)["parent"] == (Item | None)
restored = loads(dumps(item))
assert restored == item
[restored.name, restored.parent.name]
"""
    assert await toolkit.run_code(code) == '["child", "parent"]'


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_shell_refusal")
async def test_run_code_validates_limits_and_refuses_local_execution_by_default(tmp_path: Path) -> None:
    """Refuse commands without authorization, malformed snippets, and out-of-budget arguments."""
    build = code_execution_tools()
    paths = test_runtime_paths(tmp_path)
    refused = await build(tmp_path, runtime_paths=paths).run_code("raise AssertionError")
    assert isinstance(refused, ToolOutcome)
    assert refused.is_error
    assert "allow_shell_without_worker" in refused.content
    toolkit = build(tmp_path, runtime_paths=paths, allow_without_worker=True)
    for code, kwargs, expected in (
        (" ", {}, "non-blank"),
        ("ü" * (32 * 1024 + 1), {}, "64 KiB"),
        ("pass", {"timeout": 0}, "120 seconds"),
        ("pass", {"timeout": 121}, "shell or workflow"),
        ("pass", {"tail": 0}, "tail must be positive"),
        ("pass", {"worker": "box"}, "worker"),
    ):
        result = await toolkit.run_code(code, **kwargs)
        assert isinstance(result, ToolOutcome)
        assert result.is_error
        assert expected in result.content
    properties = adapt_toolkit(toolkit, key="code_execution").functions[0].parameters["properties"]
    assert not {"worker", "resource_profile", "sandbox", "mount_dir", "mount_read_only"} & properties.keys()


@pytest.mark.asyncio
async def test_foreground_code_spills_and_can_save_to_an_explicit_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Keep code out of background jobs and preserve the shell output-file contract."""
    runtime = _helper_runtime(tmp_path, running_api)
    workspace = runtime.agent_workspace_root()
    runtime.config.agents["helper"].tools = ["code_execution"]
    runtime.config.background_tool_jobs = BackgroundToolJobsConfig(enabled=True, exclude_toolkits=[])
    runtime.config.defaults.tool_output_auto_save_threshold_bytes = 1024
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    provider.steps = [
        [
            (
                "run_code",
                {
                    "code": f"from pathlib import Path\nassert Path.cwd() == Path({str(workspace)!r})\nprint('xyz' * 1200)",
                },
            ),
            ("run_code", {"code": "print('one\\ntwo')", "tail": 1, "mindroom_output_path": "full.txt"}),
        ],
        "done",
    ]
    assert "done" in await _respond(runtime)
    spill, saved = _tool_outputs(provider)
    assert "mindroom_tool_outputs/" in spill
    assert "full.txt" in saved
    (artifact,) = (workspace / "mindroom_tool_outputs").iterdir()
    assert artifact.read_text().strip() == "xyz" * 1200
    assert (workspace / "full.txt").read_text() == "one\ntwo\n"
    offered = next(tool for tool in provider.requests[0].tools if tool.name == "run_code")
    assert "background_after" not in offered.parameters["properties"]


def test_fanout_runs_concurrently_orders_results_and_keeps_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the input order even when a later lane finishes first, and retain partial results."""
    monkeypatch.delenv("MINDROOM_SCRIPT_RUN_ID", raising=False)
    monkeypatch.delenv(AGENT_CLI_TOKEN_ENV, raising=False)
    barrier = threading.Barrier(2, timeout=3)
    finished = threading.Event()

    def first() -> int:
        barrier.wait()
        assert finished.wait(3)
        return 1

    def second() -> int:
        barrier.wait()
        finished.set()
        return 2

    assert workflow.parallel([first, second], max_concurrent=2) == [1, 2]

    def divide(n: int) -> int:
        return 12 // n

    with pytest.raises(workflow.PartialFailure) as caught:
        workflow.foreach([3, 0, 2], divide)
    assert caught.value.items == [3, 0, 2]
    assert caught.value.results == [4, None, 6]
    assert caught.value.ok == [4, 6]
    assert isinstance(caught.value.errors[1], ZeroDivisionError)
    with pytest.raises(workflow.WorkflowError, match="max_concurrent"):
        workflow.parallel([first], max_concurrent=0)
    with pytest.raises(workflow.WorkflowError, match="capture the same loop variable"):
        workflow.parallel([lambda: i for i in range(3)])  # noqa: B023 - exercise the SDK guard


def test_inline_and_durable_sdk_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject durable operations inline and reject tool access without a grant."""
    monkeypatch.delenv("MINDROOM_SCRIPT_RUN_ID", raising=False)
    monkeypatch.delenv(AGENT_CLI_TOKEN_ENV, raising=False)
    calls = [
        lambda: workflow.tool("calculator", "calculate"),
        lambda: workflow.shell("true"),
        workflow.list_tools,
        lambda: workflow.search_tools("calculate"),
        lambda: workflow.describe_tool("calculator", "calculate"),
    ]
    for call in calls:
        with pytest.raises(workflow.ToolError, match="no MindRoom tool bridge") as caught:
            call()
        assert caught.value.kind == "unavailable"
    monkeypatch.setenv(AGENT_CLI_TOKEN_ENV, "unused-grant")
    durable = [
        lambda: workflow.agent("question"),
        lambda: workflow.spawn("child"),
        lambda: workflow.ask_user("confirm"),
        lambda: workflow.phase("test"),
        lambda: workflow.log("progress"),
        workflow.now,
        workflow.random,
        lambda: workflow.send("child", "hello"),
        workflow.inbox,
        lambda: workflow.state.get("key"),
        lambda: workflow.state.set("key", 1),
        lambda: workflow.run("child"),
    ]
    for call in durable:
        with pytest.raises(workflow.WorkflowError, match="only available inside durable workflows"):
            call()
    monkeypatch.setenv("MINDROOM_SCRIPT_RUN_ID", "durable-wins")
    with pytest.raises(workflow.WorkflowError, match="inside main"):
        workflow.tool("calculator", "calculate")
    for call in calls[2:]:
        with pytest.raises(workflow.WorkflowError, match="only available in inline Python or CLI"):
            call()


def test_runner_executes_python_in_the_worker_interpreter(tmp_path: Path) -> None:
    """A subprocess-mode runner can import the installed SDK and pass through the call environment."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: test\n"
        "agents:\n  probe:\n    display_name: Probe\n    tools: [code_execution]\nrouter:\n  model: default\n",
    )
    paths = _paths(tmp_path, {"MINDROOM_SANDBOX_RUNNER_EXECUTION_MODE": "subprocess"})
    workspace = paths.storage_root / "agents/probe/workspace"
    response = sandbox_runner._execute_request_subprocess_sync(
        execute_call(
            paths,
            tool_name="code_execution",
            function_name="run_code",
            routing_agent_name="probe",
            base_dir=str(workspace),
            kwargs={"code": 'import os\n[os.environ.get("PROBE"), parallel([lambda: 7])]', "timeout": 5},
            execution_env={"PROBE": "call-value"},
            environment=CallEnvironment(set_names=["PROBE"]),
        ),
    )
    assert response.ok, response.error
    assert response.result == '["call-value", [7]]'


def test_shell_without_a_final_exit_status_is_indeterminate(monkeypatch: pytest.MonkeyPatch) -> None:
    """A background handle or malformed result is not a final shell exit."""
    for result in ("continued in background", {"output": "not done"}):
        monkeypatch.setattr(workflow, "tool", lambda *_args, **_kwargs: result)  # noqa: B023 - consumed this iteration.
        with pytest.raises(workflow.ToolError, match="final exit status") as caught:
            workflow.shell("command")
        assert caught.value.kind == "indeterminate"


@pytest.mark.parametrize("worker_tool", ["shell", "code_execution"])
def test_mixed_placement_uses_the_url_reachable_from_each_tool(
    tmp_path: Path,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
    worker_tool: str,
) -> None:
    """Resolve separate loopback and worker URLs when only one execution tool is routed."""
    runtime = _helper_runtime(tmp_path, running_api)
    config = runtime.config
    config.agents["helper"].tools = ["code_execution", "shell"]
    config.agents["helper"].worker_tools = [worker_tool]
    paths = replace(
        runtime.runtime_paths,
        process_env={
            "MINDROOM_WORKER_BACKEND": "kubernetes",
            "MINDROOM_API_KEY": "test-key",
            "MINDROOM_AGENT_CLI_PRIMARY_URL": "http://primary:8765",
        },
    )
    addr = get_api_server_address()
    assert addr is not None
    for name in ("code_execution", "shell"):
        assert not minimal_shell_problems(config, paths, "helper", toolkit=name)
        shell_env = agent_cli_shell_env(config, paths, "helper", "grant", toolkit=name)
        assert shell_env.api_url == ("http://primary:8765" if name == worker_tool else addr.base_url)


@pytest.mark.asyncio
@pytest.mark.parametrize(("mount", "read_only"), [(None, False), ("repo", False), ("repo", True)])
async def test_named_sandbox_code_request_isolated(tmp_path: Path, mount: str | None, read_only: bool) -> None:
    """Named sandboxes drop all call secrets and cannot save an explicit output path."""
    paths = _paths(tmp_path, _K8S_ENV)
    config = _config(paths)
    if mount is not None:
        (agent_workspace_root_path(paths.storage_root, "leader") / mount).mkdir(parents=True)
    target = ResolvedWorkerTarget(
        worker_scope="user_agent",
        routing_agent_name="leader",
        execution_identity=_identity(),
        tenant_id=None,
        account_id=None,
        worker_key=_NORMAL_KEY,
        private_agent_names=frozenset(),
    )
    stand_ins = sandbox_proxy.worker_stand_ins(
        "code_execution",
        object(),
        runtime_paths=paths,
        credentials_manager=None,
        worker_target=target,
        runtime_config=config,
        tools=builtin_tool_registry(),
        extra_env_passthrough="EXTRA_SECRET",
    )
    stand_ins = replace(stand_ins, execution_env={"EXECUTION_SECRET": "hidden"})
    toolkit = code_execution_tools()(runtime_paths=paths, named_workers=True)
    argv = {"code": "1 + 1", "worker": "box", "sandbox": True, "mount_dir": mount, "mount_read_only": read_only}
    async with execution_resources(response=True, jobs_enabled=False):
        with idle_worker_cleanup_owner(), named_worker_owner("sandbox-probe"):
            named = sandbox_proxy._named_worker_call(stand_ins, toolkit.run_code, (), argv)
        assert named is not None
        assert named.sandbox is not None
        worker = MagicMock(named_workers_max=10)
        worker.named_worker_keys.return_value = frozenset()
        with (
            bound_agent_cli_shell_env(AgentCliShellEnv("http://primary:8765", "grant"), window="test"),
            collected_tool_environment(ToolEnvironment(values={"CALL_SECRET": "hidden"}, pass_through=("CALL_*",))),
        ):
            request, _, admitted = sandbox_proxy._build_execute_request(
                stand_ins,
                worker_manager=worker,
                function_name="run_code",
                wire_args=[],
                wire_kwargs=argv,
                start=False,
                named=named,
            )
            assert request.sandbox
            assert admitted == named.sandbox
            assert request.execution_env == {}
            assert request.environment == CallEnvironment()
            assert request.extra_env_passthrough is None
            with pytest.raises(NamedWorkerError, match="mindroom_output_path is not supported"):
                sandbox_proxy._build_execute_request(
                    stand_ins,
                    worker_manager=worker,
                    function_name="run_code",
                    wire_args=[],
                    wire_kwargs={**argv, "mindroom_output_path": "out.txt"},
                    start=False,
                    named=named,
                )
    # Recreate the sandbox's request environment, with no CLI grant and a real interpreter.
    isolated = code_execution_tools()(
        tmp_path,
        in_sandbox_request=True,
        runtime_paths=replace(
            paths,
            process_env={
                SANDBOX_RUNTIME_ENV_BY_KEY["runner_mode"]: "1",
                **request.execution_env,
            },
        ),
    )
    code = """\
import os
for key in ('MINDROOM_AGENT_CLI_TOKEN', 'EXECUTION_SECRET', 'EXTRA_SECRET', 'CALL_SECRET'):
    assert key not in os.environ
try:
    tool("calculator", "calculate")
except ToolError as exc:
    assert exc.kind == "unavailable"
else:
    raise AssertionError('tool bridge leaked')
foreach(range(3), lambda i: i*i)
"""
    assert await isolated.run_code(code) == "[0, 1, 4]"
    policy = ToolOutputFilePolicy(tmp_path, auto_save_threshold_bytes=1024)
    if mount is not None and not read_only:
        function = with_output_files(adapt_toolkit(isolated).functions[0], policy)
        result = await function.entrypoint(code="print('x' * 3500)")
        final = sandbox_proxy._format_named_worker_result(result, header="[worker: box]", admitted_sandbox=admitted)
        assert isinstance(final, dict)
        assert final["mindroom_tool_output"]["path"].startswith("repo/mindroom_tool_outputs/")
