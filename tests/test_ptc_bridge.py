"""Exercise the live tool bridge from Python and across its HTTP authority boundary."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest

from mindroom import agents
from mindroom.agent_cli import turn as cli_turn
from mindroom.agent_cli.cli_shell_agent import bind_standard_cli
from mindroom.agent_cli.cli_shell_window import STANDARD_CLI_NOTE
from mindroom.agent_cli.client import AgentCliClient, AgentCliRefusedError
from mindroom.agent_cli.events import stream_cli_events
from mindroom.agent_cli.lifetime import response_cli_lifetime
from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.agent_cli.session import CliTurnOwner
from mindroom.agent_cli.shell_contract import AGENT_CLI_WINDOW_HEADER, AgentCliShellEnv
from mindroom.agent_cli.workflow_bridge import CliBackend
from mindroom.config.models import ToolConfigEntry
from mindroom.custom_tools.job import JobTools
from mindroom.llm.events import ToolCompleted
from mindroom.run_storage import RunStorage
from mindroom.runtime_state import get_api_server_address
from mindroom.tool_system.agent_tool_calls import DeferredAgentToolkit
from mindroom.tool_system.output_files import ToolOutputFilePolicy, with_output_files
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import ToolGate, ToolOutcome
from mindroom.tool_system.toolkits import adapt_toolkit
from mindroom.tools.code_execution import code_execution_tools
from mindroom.tools.shell import shell_tools
from mindroom.workflow import ToolError
from tests.conftest import live_turn_tools_for_test, test_runtime_paths
from tests.minimal_agent_fixtures import ScriptedProvider
from tests.test_agent_cli_authority import _catalog as catalog_for_runtime
from tests.test_agent_cli_authority import _turn_context
from tests.test_agent_cli_shell_access import running_api  # noqa: F401 - pytest fixture
from tests.test_agent_cli_standard_mode import _helper_runtime, _respond, _tool_output
from tests.test_agent_tool_calls import _catalog, _toolkit
from tests.turn_model_helpers import turn_model

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from mindroom.agent_cli.session import TurnToolRegistry
    from mindroom.agent_cli.turn import LiveTurnTools
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_access import ToolKey
    from mindroom.tool_system.tool_function import AdaptedToolkit


def _build(runtime: ToolRuntimeContext, *, enable_cli: bool = True) -> agents.AgentBuild:
    return agents.create_agent(
        "helper",
        runtime.config,
        runtime.runtime_paths,
        runtime.execution_identity,
        agent_cli_in_shell=enable_cli,
        knowledge=None,
        model=turn_model(runtime.config, runtime.runtime_paths, "helper"),
        plugins=config_plugins(runtime.config, runtime.runtime_paths),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("defer_code", [False, True])
async def test_standard_python_only_calls_deferred_calculator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
    defer_code: bool,
) -> None:
    """Call real worker-independent tools and discovery from an eager or deferred Python snippet."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].tools = [
        ToolConfigEntry(name="code_execution", defer=defer_code),
        ToolConfigEntry(name="calculator", defer=True),
        "dynamic_tools",
    ]
    build = _build(runtime)
    assert build.surface.cli_shell
    assert STANDARD_CLI_NOTE not in build.prompt.instructions
    assert build.prompt == _build(runtime, enable_cli=False).prompt
    if defer_code:
        assert "run_code" in build.request_template.deferred_tools.names
    provider = ScriptedProvider()
    provider.install(monkeypatch)
    code = """\
import json
from mindroom.workflow import tool as imported_tool
assert imported_tool is tool
for discover in (lambda: search_tools(""), lambda: list_tools(limit=0), lambda: search_tools("calculate", limit=-1)):
    try:
        discover()
    except ToolError as exc:
        assert exc.kind == "failed"
    else:
        raise AssertionError("invalid discovery was accepted")
assert search_tools("calculate", toolkit="calculator")[0]["function"] == "calculate"
assert describe_tool("calculator", "calculate")["input_schema"]["properties"]["action"]
assert not any(item.get("function") == "run_code" for item in list_tools())
print("squares", end="")
rows = foreach(range(5), lambda v: [v, json.loads(tool("calculator", "calculate", action="multiply", a=v, b=v))["result"]])
[row for row in rows if row[1] > 4]
"""
    call = (
        ("call_tool", {"name": "run_code", "arguments": {"code": code}}) if defer_code else ("run_code", {"code": code})
    )
    provider.steps = [[call], "done"]
    assert "done" in await _respond(runtime)
    assert "squares\n[[3, 9" in _tool_output(provider), _tool_output(provider)
    assert "[4, 16" in _tool_output(provider)
    assert not running_api._owners


def test_standard_prompt_unchanged_when_no_execution_tool(
    tmp_path: Path,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Do not advertise the CLI when no function can open its window."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].tools = ["calculator"]
    build = _build(runtime)
    assert not build.surface.cli_shell
    assert build.prompt == _build(runtime, enable_cli=False).prompt


@pytest.mark.asyncio
async def test_standard_deferred_bind_filters_before_dispatch(
    tmp_path: Path,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """A truly lazy toolkit is filtered too, not just functions already prepared in the provider's surface."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].tools = ["code_execution", "calculator"]
    build = _build(runtime)
    catalog = catalog_for_runtime(runtime)

    def calculate() -> list[int]:
        return [1, 2, 3]

    def must_not_run() -> str:
        pytest.fail("a blocked function was invoked")

    base = _toolkit("calculator", calculate, must_not_run)
    allowed, blocked = base.functions
    job = adapt_toolkit(JobTools(runtime.runtime_paths)).functions[0]
    deferred = replace(
        base,
        functions=(
            allowed,
            replace(blocked, name="confirm", gate=ToolGate.CONFIRM),
            replace(blocked, name="control", stop_after_call=True),
            replace(blocked, name="run_subagent", registered_toolkit="delegate"),
            replace(blocked, name="run_code", registered_toolkit="code_execution"),
            job,
        ),
    )
    materialized = []

    async def materialize() -> AdaptedToolkit:
        materialized.append(True)
        return deferred

    build = replace(
        build,
        spec=replace(
            build.spec,
            toolkits=tuple(
                toolkit
                for toolkit in build.spec.toolkits
                if not any(function.registered_toolkit == "calculator" for function in toolkit.functions)
            ),
        ),
        surface=replace(build.surface, deferred=(DeferredAgentToolkit("calculator", "lazy", materialize),)),
    )
    async with response_cli_lifetime() as lifetime:
        with tool_runtime_context(runtime):
            await bind_standard_cli(
                build,
                run=catalog.run,
                storage=RunStorage(None, catalog.session, None),
                response_context=_turn_context(),
                delegation_depth=0,
                refresh_scheduler=None,
            )
        owner = lifetime.owner
        assert owner is not None
        assert owner.code_execution_env is not None
        assert materialized == []
        result = await owner.run_native_shell(
            lambda: _python(
                tmp_path,
                """\
assert tool("calculator", "calculate") == [1, 2, 3]
for name in ("confirm", "control", "run_subagent", "run_code", "job"):
    try:
        tool("calculator", name)
    except ToolError as exc:
        assert exc.kind == "failed", (name, exc)
    else:
        raise AssertionError(f"{name} was callable")
[entry["function"] for entry in list_tools() if entry["toolkit"] == "calculator"]
""",
            ),
            cancel_on_exit=True,
            shell_env=owner.code_execution_env,
        )
        assert isinstance(result, str), result
        assert '["calculate"]' in result
        assert materialized == [True]


async def _python(tmp_path: Path, code: str, *, seconds: int = 10) -> object:
    return await code_execution_tools()(
        base_dir=tmp_path,
        runtime_paths=test_runtime_paths(tmp_path),
        allow_without_worker=True,
    ).run_code(code, timeout=seconds)


async def _owner(tmp_path: Path, registry: TurnToolRegistry, toolkits: Sequence[AdaptedToolkit]) -> LiveTurnTools:
    catalog = await _catalog(tmp_path, toolkits)

    async def authorize(_key: ToolKey | str, _arguments: dict[str, object]) -> None:
        pass

    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=authorize,
        output_file_policy=ToolOutputFilePolicy(tmp_path),
    )
    registry.register(owner)
    now = time.time_ns()
    grant = owner.issue(now_ns=now, expires_at_ns=now + 60 * 10**9)
    address = get_api_server_address()
    assert address is not None
    owner.shell_env = AgentCliShellEnv(address.base_url, grant.raw_token)
    return owner


@pytest.mark.asyncio
async def test_python_filters_large_result_and_gets_nonzero_shell_exit(
    tmp_path: Path,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Fetch structured data without spilling it, and keep shell nonzero exits as values."""

    async def read_rows() -> list[dict[str, object]]:
        return [{"id": i, "data": "✓" * 200} for i in range(1000)]

    shell = shell_tools()(base_dir=tmp_path, runtime_paths=test_runtime_paths(tmp_path), allow_without_worker=True)
    adapted = adapt_toolkit(shell, key="shell")
    saved_shell = replace(
        adapted,
        name="shell",
        functions=(with_output_files(adapted.functions[0], ToolOutputFilePolicy(tmp_path)),),
    )
    owner = await _owner(tmp_path, running_api, [_toolkit("rows", read_rows), saved_shell])

    async def command() -> AsyncIterator[object]:
        yield await owner.run_native_shell(
            lambda: _python(
                tmp_path,
                """\
import json
rows = tool("rows", "read_rows")
result = shell("printf warning; exit 7")
print(result.ok, result.exit_code, "warning" in result.output)
receipt = tool("shell", "run_shell_command", args="printf saved", mindroom_output_path="explicit.txt")
assert receipt["exit_code"] == 0
assert json.loads(receipt["output"])["mindroom_tool_output"]["path"] == "explicit.txt"
[next(row["id"] for row in rows if row["id"] == 999), len(rows)]
""",
            ),
            cancel_on_exit=True,
        )

    try:
        events = [event async for event in stream_cli_events(command())]
        result = events[-1]
        [row_trace] = [
            event.call.result
            for event in events
            if isinstance(event, ToolCompleted) and event.call.tool_name == "read_rows"
        ]
        assert isinstance(row_trace, str)
        assert row_trace.endswith("[Tool result preview truncated]")
        assert len(row_trace.encode()) <= 4096
        assert isinstance(result, str), result
        assert "False 7 True\n[999, 1000]" in result
        assert not owner._raw_results
        assert (tmp_path / "explicit.txt").read_text() == "saved"
        assert not (tmp_path / "mindroom_tool_outputs").exists()
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_raw_receipt_normalizes_python_values(
    tmp_path: Path,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Raw receipts normalize values and mapping keys the same way as durable workflows."""

    async def inspect_values() -> dict[object, object]:
        return {1: Path("report.txt"), "at": datetime(2026, 11, 28, tzinfo=UTC), "labels": {"done"}}

    owner = await _owner(tmp_path, running_api, [_toolkit("test", inspect_values)])
    operation = ToolCallOperation(
        operation="tools.call",
        call_id=uuid4(),
        toolkit="test",
        function="inspect_values",
        raw_result=True,
    )
    try:
        async with owner._window("inline"):
            await owner.operation(operation, window="inline")
            receipt = await owner.get_call(str(operation.call_id), window="inline", wait=5)
            assert receipt["status"] == "completed"
            assert receipt["outcome"] == {"1": "report.txt", "at": "2026-11-28 00:00:00+00:00", "labels": ["done"]}
    finally:
        await owner.close()


def test_refused_poll_is_indeterminate_and_names_the_submitted_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """A grant refusal when reading a receipt cannot prove the admitted call never ran."""
    client = Mock(spec=AgentCliClient)
    client.operation.return_value = {"status": "queued"}
    client.receipt.side_effect = AgentCliRefusedError("grant expired")
    monkeypatch.setattr("mindroom.agent_cli.workflow_bridge.AgentCliClient", Mock(return_value=client))
    with pytest.raises(ToolError, match="grant expired") as caught:
        CliBackend(ToolError).tool("test", "mutate", {})
    client.operation.assert_called_once()
    call_id = client.operation.call_args.args[0]["call_id"]
    client.receipt.assert_called_once_with(call_id, wait=25)
    assert caught.value.kind == "indeterminate"
    assert call_id in str(caught.value)


@pytest.mark.asyncio
async def test_raw_result_limits_and_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Fence raw HTTP results by window and grant, with a hard byte budget."""
    monkeypatch.setattr(cli_turn, "_MAX_RAW_RESULT_BYTES", 280_000)
    monkeypatch.setattr(cli_turn, "_MAX_TURN_RAW_RESULT_BYTES", 300_000)

    async def get_data(size: int, *, nonfinite: bool = False) -> dict[str, object]:
        return {"data": "x" * size, "number": float("nan") if nonfinite else 42}

    owner = await _owner(tmp_path, running_api, [_toolkit("data", get_data)])
    shell_env = owner.shell_env
    assert shell_env is not None
    headers = {"Authorization": f"Bearer {shell_env.token}", AGENT_CLI_WINDOW_HEADER: "first"}
    async with httpx.AsyncClient(base_url=f"{shell_env.api_url}/api/agent-cli/", headers=headers) as client:

        async def call(size: int, *, nonfinite: bool = False) -> tuple[str, dict[str, object]]:
            call_id = str(uuid4())
            response = await client.post(
                "operations",
                json={
                    "operation": "tools.call",
                    "call_id": call_id,
                    "toolkit": "data",
                    "function": "get_data",
                    "arguments": {"size": size, "nonfinite": nonfinite},
                    "raw_result": True,
                },
            )
            response.raise_for_status()
            while True:
                response = await client.get(f"calls/{call_id}?wait=5")
                response.raise_for_status()
                receipt = response.json()
                if receipt["status"] in {"completed", "failed", "cancelled"}:
                    return call_id, receipt

        async with owner._window("first"), owner._window("second"):
            call_id, receipt = await call(200_000)
            assert receipt["result_ref"] is True
            assert receipt["outcome"] is None
            route = f"calls/{call_id}/result"
            response = await client.get(route)
            assert response.status_code == 200
            assert response.json() == {"data": "x" * 200_000, "number": 42}
            assert response.headers["cache-control"] == "no-store"
            wrong = {AGENT_CLI_WINDOW_HEADER: "second"}
            assert (await client.get(route, headers=wrong)).status_code == 401
            assert (await client.get(route, headers={"Authorization": "Bearer bad-grant"})).status_code == 401
            small_id, small = await call(10)
            assert small["result_ref"] is False
            assert small["outcome"] == {"data": "x" * 10, "number": 42}
            assert (await client.get(f"calls/{small_id}", headers=wrong)).status_code == 401
            assert (await client.post(f"calls/{small_id}/cancel", headers=wrong)).status_code == 401
            for size, nonfinite, detail in (
                (300_000, False, "per-call limit"),
                (150_000, False, "live turn limit"),
                (1, True, "strict JSON"),
            ):
                _, failed = await call(size, nonfinite=nonfinite)
                assert failed["status"] == "failed"
                assert not failed["result_ref"]
                assert detail in str(failed["outcome"])
        assert (await client.get(route)).status_code == 401
        assert not owner._raw_results
        async with owner._window("first"):
            call_id, receipt = await call(200_000)
            assert receipt["status"] == "completed"
            assert receipt["result_ref"]
            owner.revoke()
            assert (await client.get(f"calls/{call_id}/result")).status_code == 401
    await owner.close()


@pytest.mark.asyncio
async def test_timeout_kills_snippet_and_cancels_in_flight_rpc(
    tmp_path: Path,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """A child timing out cancels its admitted tool call and drains the window."""
    entered = asyncio.Event()
    stopped = asyncio.Event()

    async def wait_for_forever() -> str:
        entered.set()
        try:
            await asyncio.Future()
        finally:
            stopped.set()
        return "never reached"

    owner = await _owner(tmp_path, running_api, [_toolkit("test", wait_for_forever)])
    try:
        async with asyncio.timeout(10):
            result = await owner.run_native_shell(
                lambda: _python(tmp_path, 'tool("test", "wait_for_forever")', seconds=2),
                cancel_on_exit=True,
            )
        assert entered.is_set()
        async with asyncio.timeout(1):
            await stopped.wait()
            await asyncio.gather(*owner._active, return_exceptions=True)
        assert isinstance(result, ToolOutcome)
        assert result.is_error
        assert not result.counts_as_tool_failure
        assert "Stopped after 2s" in result.content
        assert all(task.done() for task in owner._active)
        assert not owner._windows
        assert {call.receipt.status for call in owner._calls.values()} == {"cancelled"}
    finally:
        await owner.close()


@pytest.mark.asyncio
async def test_inline_deadline_does_not_join_a_started_sync_tool(
    tmp_path: Path,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Timeout returns while the sync body still owns the catalog; turn close joins it safely."""
    started = threading.Event()
    release = threading.Event()

    def slow_tool() -> str:
        started.set()
        assert release.wait(10)
        return "finished"

    owner = await _owner(tmp_path, running_api, [_toolkit("test", slow_tool)])
    before = time.monotonic()
    try:
        result = await owner.run_native_shell(
            lambda: _python(tmp_path, 'tool("test", "slow_tool")', seconds=1),
            cancel_on_exit=True,
        )
        assert started.is_set()
        assert time.monotonic() - before < 3
        assert isinstance(result, ToolOutcome)
        assert "Stopped after 1s" in result.content
        assert not owner._windows
        assert owner.catalog._active_calls == 1
        [task] = owner._active
        assert not task.done()
    finally:
        release.set()
        await owner.close()
    assert task.done()
    assert owner.catalog._active_calls == 0


@pytest.mark.asyncio
async def test_late_raw_result_is_not_retained_after_inline_window_closes(
    tmp_path: Path,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Even if a cancelled tool returns a value, the closed window cannot grow its result buffer."""
    started = asyncio.Event()

    async def finishes_on_cancel() -> str:
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            return "x" * 200_000
        return "never reached"

    owner = await _owner(tmp_path, running_api, [_toolkit("test", finishes_on_cancel)])
    operation = ToolCallOperation(
        operation="tools.call",
        call_id=uuid4(),
        toolkit="test",
        function="finishes_on_cancel",
        raw_result=True,
    )
    try:
        async with asyncio.timeout(2):
            async with owner._window("inline", cancel_on_exit=True):
                await owner.operation(operation, window="inline")
                await started.wait()
                [task] = owner._active
            await task
        assert not owner._raw_results
        call = owner._calls[str(operation.call_id)]
        assert call.raw_size == 0
        assert call.receipt.status == "cancelled"
    finally:
        await owner.close()
