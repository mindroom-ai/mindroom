"""Exercise inline Python through the stock shell and the live bridge's HTTP boundary."""

from __future__ import annotations

import asyncio
import json
import selectors
import shlex
import signal
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest

from mindroom import ai, workflow
from mindroom.agent_cli.client import AgentCliClient, AgentCliRefusedError
from mindroom.agent_cli.json_io import MAX_RAW_RESULT_BYTES
from mindroom.agent_cli.main import main
from mindroom.agent_cli.session import CliTurnOwner
from mindroom.agent_cli.shell_contract import (
    AGENT_CLI_TOKEN_ENV,
    AGENT_CLI_URL_ENV,
    AGENT_CLI_WINDOW_ENV,
    AGENT_CLI_WINDOW_HEADER,
)
from mindroom.agent_cli.workflow_bridge import CliBackend, record_calls
from mindroom.config.models import ToolConfigEntry
from mindroom.llm.events import TextDelta, ToolCompleted
from mindroom.llm.media import File
from mindroom.runtime_state import get_api_server_address
from mindroom.script_runs.launch_contract import ENTRY_ENV, RUN_ID_ENV
from mindroom.tool_system import toolkit_builder
from mindroom.tool_system.authoring import Toolkit, passthrough_tool
from mindroom.tool_system.output_files import ToolOutputFilePolicy
from mindroom.tool_system.runtime_context import tool_runtime_context
from mindroom.tool_system.tool_function import ToolValue
from tests.conftest import live_turn_tools_for_test
from tests.delegation_helpers import ScriptedAgents
from tests.identity_helpers import persist_entity_accounts
from tests.minimal_agent_fixtures import ScriptedProvider, offered_tools
from tests.test_agent_cli_authority import _turn_context
from tests.test_agent_cli_shell_access import running_api  # noqa: F401 - pytest fixture
from tests.test_agent_cli_standard_mode import _helper_runtime, _tool_output
from tests.test_agent_tool_calls import _catalog, _toolkit
from tests.test_delegation_minimal_mode import _config, _leader_turn, _live_context, _paths
from tests.test_script_gateway_transport import _workflow_lane
from tests.workflow_helpers import FakeWorkflowGateway, completed, sdk_env

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from mindroom.agent_cli.session import TurnToolRegistry
    from mindroom.agent_cli.turn import LiveTurnTools
    from mindroom.agent_modes import AgentMode
    from mindroom.response_turn import ResponseTurnContext
    from mindroom.tool_system.runtime_context import ToolRuntimeContext
    from mindroom.tool_system.tool_access import ToolKey
    from mindroom.tool_system.tool_function import AdaptedToolkit


def _turn(runtime: ToolRuntimeContext, mode: AgentMode) -> ResponseTurnContext:
    return replace(
        _turn_context(),
        agent_mode=mode,
        run_id=None,
        prompt="Compute a short answer using your tools",
        execution_identity=runtime.execution_identity,
        supports_native_tool_approval=True,
    )


@pytest.mark.asyncio
async def test_standard_shell_composes_tools_with_inline_python(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Discover deferred tools and a paged schema, then filter raw rows without flooding the provider or trace."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].tools = [
        "shell",
        ToolConfigEntry(name="calculator", defer=True),
        "dynamic_tools",
        "filesystem",
    ]
    # One synthetic tool returns both a multi-page schema and over 64 KiB of structured data.
    description = "example " * 60
    properties = {f"property_{i}": {"type": "string", "description": description} for i in range(100)}

    @passthrough_tool(parameters={"type": "object", "properties": properties})
    async def read_rows() -> list[dict[str, object]]:
        return [{"id": i, "data": "✓" * 200} for i in range(1000)]

    original = toolkit_builder.get_tool_by_name

    def build(name: str, *args: object, **kwargs: object) -> object:
        if name == "filesystem":
            return Toolkit(name="filesystem", tools=[read_rows])
        return original(name, *args, **kwargs)

    monkeypatch.setattr(toolkit_builder, "get_tool_by_name", build)
    code = f"""\
import json
from mindroom.workflow import tool as imported_tool
assert imported_tool is tool
assert "calculate" in {{item["function"] for item in list_tools()}}
assert len(list_tools(limit=1)) == 1
assert search_tools("calculate", toolkit="calculator")[0]["function"] == "calculate"
calculator = describe_tool("calculator")
assert calculator["function"] == "calculate"
assert calculator["input_schema"]["properties"]["action"]
schema = describe_tool("filesystem", "read_rows")["input_schema"]
assert all(f"property_{{i}}" in schema["properties"] for i in range(100))
assert schema["properties"]["property_99"]["description"] == {description!r}
calculation = json.loads(tool("calculator.calculate", action="add", a=2, b=3))["result"]
rows, result = parallel([lambda: tool("filesystem"), lambda: shell("printf warning; exit 7", cached=False)])
assert not result.ok and "warning" in result.output
[next(row["id"] for row in rows if row["id"] == 999), len(rows), calculation, result.exit_code]
"""
    command = f"mindroom-agent python -c {shlex.quote(code)}"
    provider = ScriptedProvider(steps=[[("run_shell_command", {"args": command})]])
    provider.install(monkeypatch)
    context = _turn(runtime, "standard")
    with tool_runtime_context(runtime):
        events = [event async for event in ai.stream_agent_response(context, runtime.runtime_paths, runtime.config)]

    assert any(isinstance(event, TextDelta) and "done" in event.text for event in events)
    first = provider.requests[0]
    assert "run_shell_command" in offered_tools(first)
    assert "calculate" in first.deferred_tools.names
    output = _tool_output(provider)
    assert json.loads(output.strip()) == [999, 1000, 5, 7], output
    assert "✓" not in output
    [row_trace] = [
        event.call.result
        for event in events
        if isinstance(event, ToolCompleted) and event.call.tool_name == "read_rows"
    ]
    assert isinstance(row_trace, str)
    assert row_trace.endswith("[Tool result preview truncated]")
    assert len(row_trace.encode()) <= 4 * 1024
    assert not running_api._owners


@pytest.mark.asyncio
async def test_minimal_bash_runs_inline_python_against_the_live_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Minimal mode offers only Bash; Python on stdin still reaches the deferred calculator."""
    runtime = _helper_runtime(tmp_path, running_api)
    runtime.config.agents["helper"].tools = ["shell", ToolConfigEntry(name="calculator", defer=True)]
    command = """\
mindroom-agent python - <<'PY'
import json
result = tool("calculator", "calculate", action="multiply", a=6, b=7)
{"answer": json.loads(result)["result"]}
PY
"""
    provider = ScriptedProvider(steps=[[("bash", {"command": command})]])
    provider.install(monkeypatch)
    with tool_runtime_context(runtime):
        response = await ai.ai_response(_turn(runtime, "minimal"), runtime.runtime_paths, runtime.config)
    assert "done" in response.text
    assert offered_tools(provider.requests[0]) == ["bash"]
    output = _tool_output(provider)
    assert json.loads(output.strip()) == {"answer": 42}, output
    assert not running_api._owners


@pytest.mark.asyncio
async def test_raw_delegation_keeps_child_bash_output_and_bounds_parent_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """A raw delegate's preview policy must not clip Bash output in the minimal child's next model request."""
    config = _config(helper_tools=["shell"])
    config.agents["leader"].tools = ["shell"]
    config.agents["leader"].memory_backend = "file"
    paths = _paths(tmp_path, {})
    persist_entity_accounts(config, paths)
    runtime = _live_context(config, paths)
    runtime.orchestrator.agent_cli_registry = running_api

    bash_output = "x" * (8 * 1024) + "end of Bash output"
    child_report = "Report: " + "y" * (8 * 1024) + "end of child report"
    child = ScriptedProvider(steps=[[("bash", {"command": f"printf %s {shlex.quote(bash_output)}"})], child_report])
    code = """\
report = tool("delegate", "run_subagent", agent_name="helper", task="Report", title="Report", minimal=True)
assert report.startswith("Report: ") and "end of child report" in report, report
"child report received"
"""
    command = f"mindroom-agent python -c {shlex.quote(code)}"
    leader = ScriptedProvider(steps=[[("bash", {"command": command})]])
    ScriptedAgents({"leader": leader, "helper": child}).install(monkeypatch)
    identity = runtime.execution_identity
    context = replace(_leader_turn(identity, agent_mode="minimal"), prompt="Delegate", execution_identity=identity)
    with tool_runtime_context(runtime):
        events = [event async for event in ai.stream_agent_response(context, paths, config)]

    assert offered_tools(child.requests[0]) == ["bash"]
    assert _tool_output(child).strip() == bash_output
    assert json.loads(_tool_output(leader)) == "child report received"
    [preview] = [
        event.call.result
        for event in events
        if isinstance(event, ToolCompleted) and event.call.tool_name == "run_subagent"
    ]
    assert isinstance(preview, str)
    assert preview.endswith("[Tool result preview truncated]")
    assert len(preview.encode()) <= 4 * 1024


@asynccontextmanager
async def _live_bridge(
    tmp_path: Path,
    registry: TurnToolRegistry,
    toolkit: AdaptedToolkit,
) -> AsyncIterator[tuple[LiveTurnTools, httpx.AsyncClient]]:
    catalog = await _catalog(tmp_path, [toolkit])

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
    try:
        async with httpx.AsyncClient(
            base_url=f"{address.base_url}/api/agent-cli/",
            headers={"Authorization": f"Bearer {grant.raw_token}"},
            timeout=10.0,
            trust_env=False,
        ) as client:
            yield owner, client
    finally:
        await owner.close()
        registry.unregister(owner)


async def _submit(
    client: httpx.AsyncClient,
    function: str,
    *,
    window: str,
    raw: bool = True,
    **arguments: object,
) -> str:
    call_id = str(uuid4())
    response = await client.post(
        "operations",
        headers={AGENT_CLI_WINDOW_HEADER: window},
        json={
            "operation": "tools.call",
            "call_id": call_id,
            "toolkit": "data",
            "function": function,
            "arguments": arguments,
        }
        | ({"raw_result": True} if raw else {}),
    )
    response.raise_for_status()
    return f"calls/{call_id}"


async def _receipt(client: httpx.AsyncClient, route: str, *, window: str) -> dict[str, object]:
    async with asyncio.timeout(10):
        while True:
            response = await client.get(route, params={"wait": 5}, headers={AGENT_CLI_WINDOW_HEADER: window})
            response.raise_for_status()
            receipt = response.json()
            if receipt["status"] in {"completed", "failed", "cancelled"}:
                return receipt


def test_sdk_describes_a_toolkit_without_sending_a_function(monkeypatch: pytest.MonkeyPatch) -> None:
    """The SDK sends a toolkit-only selector when callers omit the function."""
    monkeypatch.setenv(AGENT_CLI_TOKEN_ENV, "test-grant")
    client = Mock(spec=AgentCliClient)
    descriptor = {"toolkit": "calculator", "function": "calculate"}
    client.operation.return_value = descriptor
    monkeypatch.setattr("mindroom.agent_cli.workflow_bridge.AgentCliClient", Mock(return_value=client))

    assert workflow.describe_tool("calculator") == descriptor
    client.operation.assert_called_once_with({"operation": "tools.describe", "toolkit": "calculator"})


@pytest.mark.asyncio
async def test_sdk_describes_a_dotted_name_suggested_by_the_live_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Follow the server's disambiguation hint with the inline SDK."""

    async def list_items() -> list[str]:
        return ["example"]

    async def read_item(name: str) -> str:
        """Read an item by name."""
        return name

    toolkit = _toolkit("multi_fn_toolkit", list_items, read_item)
    async with _live_bridge(tmp_path, running_api, toolkit) as (owner, client), owner._window("describe"):
        monkeypatch.delenv(RUN_ID_ENV, raising=False)
        monkeypatch.setenv(AGENT_CLI_WINDOW_ENV, "describe")
        monkeypatch.setenv(AGENT_CLI_URL_ENV, str(client.base_url.copy_with(path="/")))
        monkeypatch.setenv(AGENT_CLI_TOKEN_ENV, client.headers["Authorization"].removeprefix("Bearer "))

        with pytest.raises(workflow.ToolError, match=r"specify TOOLKIT\.FUNCTION") as ambiguous:
            await asyncio.to_thread(workflow.describe_tool, "multi_fn_toolkit")
        assert ambiguous.value.kind == "failed"
        assert "list_items, read_item" in str(ambiguous.value)

        descriptor = await asyncio.to_thread(workflow.describe_tool, "multi_fn_toolkit.read_item")
        assert descriptor["toolkit"] == "multi_fn_toolkit"
        assert descriptor["function"] == "read_item"
        assert descriptor["description"] == "Read an item by name."
        schema = descriptor["input_schema"]
        assert isinstance(schema, dict)
        assert schema["properties"]["name"]["type"] == "string"

        for name in (".fn", "tk."):
            with pytest.raises(workflow.ToolError, match=r"describe_tool\(\) requires TOOLKIT") as malformed:
                await asyncio.to_thread(workflow.describe_tool, name)
            assert malformed.value.kind == "failed"


def _assert_result_unavailable(receipt: dict[str, object], detail: str) -> None:
    assert receipt["status"] == "completed"
    assert receipt["error_kind"] == "result_unavailable"
    assert receipt["result_ref"] is False
    assert detail in str(receipt["outcome"])


@pytest.mark.asyncio
async def test_raw_receipts_are_strict_json_and_private_to_their_window(
    tmp_path: Path,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Normalize ordinary Python values; refuse non-finite numbers and cross-window or stale reads."""

    async def inspect_values(*, nonfinite: bool = False) -> dict[object, object]:
        return {
            1: Path("report.txt"),
            "at": datetime(2026, 11, 28, tzinfo=UTC),
            "values": {float("nan") if nonfinite else 42},
        }

    async def read_data(size: int) -> str:
        return "✓" * size

    toolkit = _toolkit("data", inspect_values, read_data)
    async with _live_bridge(tmp_path, running_api, toolkit) as (owner, client):
        first = {AGENT_CLI_WINDOW_HEADER: "first"}
        second = {AGENT_CLI_WINDOW_HEADER: "second"}
        async with owner._window("first"), owner._window("second"):
            small = await _submit(client, "inspect_values", window="first")
            receipt = await _receipt(client, small, window="first")
            assert receipt["status"] == "completed"
            assert receipt["outcome"] == {"1": "report.txt", "at": "2026-11-28 00:00:00+00:00", "values": [42]}
            assert receipt["result_ref"] is False
            bad = await _submit(client, "inspect_values", window="first", nonfinite=True)
            _assert_result_unavailable(await _receipt(client, bad, window="first"), "strict JSON")

            large = await _submit(client, "read_data", window="first", size=32 * 1024)
            receipt = await _receipt(client, large, window="first")
            assert receipt["status"] == "completed"
            assert receipt["result_ref"] is True
            assert receipt["outcome"] is None
            raw = await client.get(f"{large}/result", headers=first)
            assert raw.status_code == 200
            assert raw.json() == "✓" * (32 * 1024)
            assert raw.headers["cache-control"] == "no-store"
            assert (await client.get(f"{large}/result", headers=first)).content == raw.content
            assert (await client.get(f"{small}/result", headers=first)).status_code == 401
            for route in (small, large, f"{large}/result"):
                assert (await client.get(route, headers=second)).status_code == 401
            assert (await client.post(f"{small}/cancel", headers=second)).status_code == 401
            invalid = {**first, "Authorization": "Bearer invalid"}
            assert (await client.get(f"{large}/result", headers=invalid)).status_code == 401
            ordinary = await _submit(client, "read_data", window="first", size=1, raw=False)

        for route in (small, large, f"{large}/result"):
            assert (await client.get(route, headers=first)).status_code == 401
        assert all(call.raw_bytes is None for call in owner._calls.values())
        # Baseline JSON calls retain their normal receipt, even when their caller did not wait before leaving.
        response = await client.get(ordinary)
        response.raise_for_status()
        receipt = response.json()
        assert receipt["status"] == "completed"
        assert receipt["outcome"] == "✓"


@pytest.mark.asyncio
async def test_unavailable_raw_result_retains_registered_attachments(
    tmp_path: Path,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """A completed call can deliver an attachment even when its text exceeds the result budget."""

    async def export_report() -> ToolValue:
        return ToolValue(
            content="x" * MAX_RAW_RESULT_BYTES,
            files=(File(content=b"report", filename="report.txt"),),
        )

    async with _live_bridge(tmp_path, running_api, _toolkit("data", export_report)) as (owner, client):
        owner.catalog.authority = replace(owner.catalog.runtime_context, storage_path=tmp_path / "storage")
        async with owner._window("first"):
            route = await _submit(client, "export_report", window="first")
            receipt = await _receipt(client, route, window="first")
            _assert_result_unavailable(receipt, "per-call limit")
            attachments = receipt["attachments"]
            attachment_ids = owner.catalog.runtime_context.runtime_attachment_ids
            assert len(attachment_ids) == 1
            assert isinstance(attachments, list)
            assert [item["attachment_id"] for item in attachments] == attachment_ids


@pytest.mark.asyncio
async def test_raw_byte_budget_is_per_call_and_shared_across_live_windows(
    tmp_path: Path,
    running_api: TurnToolRegistry,  # noqa: F811 - pytest fixture
) -> None:
    """Count UTF-8 bytes against 8 MiB per call and 32 MiB per turn; closing a window frees its budget."""

    async def read_data(size: int) -> str:
        return "é" * size

    async with _live_bridge(tmp_path, running_api, _toolkit("data", read_data)) as (owner, client):

        async def call(size: int, window: str = "first") -> dict[str, object]:
            route = await _submit(client, "read_data", size=size, window=window)
            return await _receipt(client, route, window=window)

        at_limit = (8 * 1024 * 1024 - 2) // 2  # Two bytes per character and two surrounding JSON quotes.
        async with owner._window("second"):
            async with owner._window("first"):
                _assert_result_unavailable(await call(at_limit + 1), "per-call limit")
                for _ in range(4):
                    receipt = await call(at_limit)
                    assert receipt["status"] == "completed"
                    assert receipt["result_ref"] is True
                _assert_result_unavailable(await call(1, "second"), "live turn limit")
            receipt = await call(1, "second")
            assert receipt["status"] == "completed"
            assert receipt["outcome"] == "é"


def test_sdk_distinguishes_a_completed_call_without_a_result_from_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """An unavailable result does not make it safe to repeat a call that already ran."""
    client = Mock(spec=AgentCliClient)
    client.operation.return_value = {"status": "queued"}
    client.receipt.return_value = {
        "status": "completed",
        "error_kind": "result_unavailable",
        "outcome": "Tool result must be strict JSON",
        "result_ref": False,
    }
    monkeypatch.setattr("mindroom.agent_cli.workflow_bridge.AgentCliClient", Mock(return_value=client))
    backend = CliBackend(workflow.ToolError)
    with pytest.raises(workflow.ToolError, match=r"(?i)do not retry") as caught:
        backend.tool("test", "mutate", {})
    assert caught.value.kind == "indeterminate"
    client.operation.assert_called_once()
    call_id = client.operation.call_args.args[0]["call_id"]
    assert (caught.value.call_id, caught.value.status) == (call_id, "completed")
    assert call_id in str(caught.value)
    assert "strict JSON" in str(caught.value)
    client.receipt.assert_called_once_with(call_id, wait=25)
    client.call_result.assert_not_called()

    client.receipt.return_value = {"status": "failed", "error_kind": None, "outcome": "Tool raised an error"}
    with pytest.raises(workflow.ToolError, match="Tool raised an error") as failed:
        backend.tool("test", "mutate", {})
    assert failed.value.kind == "failed"
    assert failed.value.status == "failed"


def test_refused_poll_is_indeterminate_and_names_the_submitted_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """A grant refusal when reading a receipt cannot prove the admitted call never ran."""
    client = Mock(spec=AgentCliClient)
    client.operation.return_value = {"status": "queued"}
    client.receipt.side_effect = AgentCliRefusedError("grant expired")
    monkeypatch.setattr("mindroom.agent_cli.workflow_bridge.AgentCliClient", Mock(return_value=client))
    with pytest.raises(workflow.ToolError, match="grant expired") as caught:
        CliBackend(workflow.ToolError).tool("test", "mutate", {})
    client.operation.assert_called_once()
    call_id = client.operation.call_args.args[0]["call_id"]
    client.receipt.assert_called_once_with(call_id, wait=25)
    assert caught.value.kind == "indeterminate"
    assert (caught.value.call_id, caught.value.status) == (call_id, "indeterminate")
    assert call_id in str(caught.value)


def test_receipt_is_recorded_before_a_result_fetch_can_be_interrupted(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Even if the fetch fails, the completed call is neither cancelled nor marked unknown."""
    client = Mock(spec=AgentCliClient)
    client.operation.return_value = {"status": "completed", "result_ref": True}
    monkeypatch.setattr("mindroom.agent_cli.workflow_bridge.AgentCliClient", Mock(return_value=client))

    with record_calls() as recorder:

        def fetch_result(_call_id: str) -> object:
            recorder.stop()
            msg = "lost result"
            raise AgentCliRefusedError(msg)

        client.call_result.side_effect = fetch_result
        with pytest.raises(workflow.ToolError, match="lost result") as caught:
            CliBackend(workflow.ToolError).tool("test", "mutate", {})
        recorder.report_failure()
    assert (caught.value.kind, caught.value.status) == ("indeterminate", "completed")
    client.cancel.assert_not_called()
    assert "completed=1 failed=0 cancelled=0 indeterminate=0" in capsys.readouterr().err


def test_inline_cache_control_is_ignored_but_mapping_can_pass_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inline calls keep ignoring cache control; the positional mapping supplies the tool argument."""
    monkeypatch.delenv(RUN_ID_ENV, raising=False)
    monkeypatch.setenv(AGENT_CLI_TOKEN_ENV, "test-grant")
    client = Mock(spec=AgentCliClient)
    client.operation.return_value = {"status": "completed", "outcome": {"exit_code": 0, "output": "ok"}}
    monkeypatch.setattr("mindroom.agent_cli.workflow_bridge.AgentCliClient", Mock(return_value=client))

    workflow.tool("test.run", None, {"cached": "payload"}, cached=False)
    workflow.tool("test.run", cached=False)
    assert workflow.shell("true", cached=False).ok
    first, second, shell = (call.args[0] for call in client.operation.call_args_list)
    assert (first["toolkit"], first["function"], first["arguments"]) == (
        "test",
        "run",
        {"cached": "payload"},
    )
    assert second["arguments"] == {}
    assert shell["arguments"] == {"args": "true", "timeout": 3600, "tail": 2000}


def test_python_failure_summary_names_noncompleted_calls_and_resets_next_run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The script can recover locally, but a failed exit still reports the server facts for the whole run."""
    monkeypatch.delenv(RUN_ID_ENV, raising=False)
    monkeypatch.setenv(AGENT_CLI_TOKEN_ENV, "test-grant")
    client = Mock(spec=AgentCliClient)
    ids: dict[str, str] = {}

    def submit(payload: dict[str, object]) -> dict[str, object]:
        function = str(payload["function"])
        ids[function] = str(payload["call_id"])
        if function == "refused":
            msg = "not submitted"
            raise AgentCliRefusedError(msg)
        if function == "unreadable":
            return {"status": "completed", "error_kind": "result_unavailable"}
        if function == "unknown":
            return {"status": "queued"}
        if function == "never_ran":
            return {"status": "cancelled", "cancel_outcome": "never_ran"}
        return {"status": function}

    client.operation.side_effect = submit
    client.receipt.side_effect = AgentCliRefusedError("grant expired")
    monkeypatch.setattr("mindroom.agent_cli.workflow_bridge.AgentCliClient", Mock(return_value=client))
    code = """\
for fn, status in {"unreadable": "completed", "failed": "failed", "refused": "failed",
                   "cancelled": "cancelled", "never_ran": "cancelled", "unknown": "indeterminate"}.items():
    try:
        tool("test", fn)
    except ToolError as error:
        assert error.status == status and error.call_id
        if fn == "cancelled":
            assert "effects may have occurred" in str(error)
        if fn == "never_ran":
            assert "never ran" in str(error)
    else:
        raise AssertionError(fn)
raise RuntimeError("script failed")
"""
    assert main(["python", "-c", code]) == 1
    summary = capsys.readouterr().err
    assert "RuntimeError: script failed" in summary
    assert "completed=1 failed=2 cancelled=2 indeterminate=1" in summary
    for status, name in [
        ("failed", "failed"),
        ("failed", "refused"),
        ("indeterminate", "unknown"),
    ]:
        assert f"{status}: {ids[name]} test.{name}" in summary
    assert f"cancelled: {ids['cancelled']} test.cancelled (effects may have occurred; check before retrying)" in summary
    assert f"cancelled: {ids['never_ran']} test.never_ran (never ran)" in summary
    assert ids["unreadable"] not in summary
    client.cancel.assert_not_called()
    assert main(["python", "-c", "raise SystemExit(7)"]) == 7
    assert capsys.readouterr().err == ""


def test_python_sigterm_reports_and_flushes_while_receipt_workers_are_blocked() -> None:
    """Withhold the poll release until the live subprocess has flushed stdout and the signal summary."""
    code = """\
import os
import signal
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

from mindroom import workflow
from mindroom.agent_cli import workflow_bridge
from mindroom.agent_cli.main import main
from mindroom.script_runs.launch_contract import RUN_ID_ENV

os.environ.pop(RUN_ID_ENV, None)
os.environ["MINDROOM_AGENT_CLI_TOKEN"] = "fake"
waiting, cancelled, released, fetching = Event(), Event(), Event(), Event()
pollers, cancellers = Barrier(2, timeout=10), Barrier(2, timeout=10)
submitted = {}

class ObservedPool(ThreadPoolExecutor):
    def submit(self, fn, *args):
        future = super().submit(fn, *args)
        result = future.result
        def observe():
            waiting.set()
            return result()
        future.result = observe
        return future

class Client:
    def operation(self, payload):
        self.n = payload["arguments"]["n"]
        submitted[self.n] = payload["call_id"]
        if self.n == 2:
            return {"status": "completed", "result_ref": True}
        return {"status": "completed" if self.n in (-1, 99) else "waiting"}

    def call_result(self, call_id):
        fetching.set()
        assert released.wait(10)
        return "read finished"

    def receipt(self, call_id, *, wait):
        assert waiting.wait(10)
        pollers.wait()
        if self.n == 0:
            assert fetching.wait(10)
            os.kill(os.getpid(), signal.SIGTERM)
            assert released.wait(10)
        else:
            assert sys.stdin.readline() == "release\\n"
            released.set()
        return {"status": "waiting"}

    def cancel(self, call_id):
        assert self.n in (0, 1) and call_id == submitted[self.n]
        cancellers.wait()
        cancelled.set()
        return {"status": "waiting"}

workflow.ThreadPoolExecutor = ObservedPool
workflow_bridge.AgentCliClient = Client
previous = signal.getsignal(signal.SIGTERM)
script = '''
print("HEAD:" + "x" * 70 + ":RETAINED")
tool("tk.fn", n=-1)
def lane(n):
    tool("tk.fn", n=n)
    if n == 2:
        try:
            tool("tk.write", n=99)
        except ToolError as exc:
            assert exc.kind == "cancelled"
            print("LATE CALL BLOCKED", flush=True)
foreach(range(5), lane, max_concurrent=3)
'''
status = main(["python", "--max-output", "128", "-c", script])
assert signal.getsignal(signal.SIGTERM) == previous
assert cancelled.wait(10) and not released.is_set() and submitted.keys() == {-1, 0, 1, 2}
print("RELEASE-ID:", submitted[1], flush=True)
raise SystemExit(status)
"""
    with (
        subprocess.Popen(
            [sys.executable, "-c", code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        ) as process,
        selectors.DefaultSelector() as selector,
    ):
        try:
            assert process.stdout is not None
            selector.register(process.stdout, selectors.EVENT_READ)
            seen = b""
            while b"RELEASE-ID:" not in seen or not seen.endswith(b"\n"):
                assert selector.select(timeout=5), seen.decode()
                data = process.stdout.read(4096)
                assert data, seen.decode()
                seen += data
            waiting_id = seen.split(b"RELEASE-ID: ", 1)[1].strip()
            assert b":RETAINED\n" in seen
            assert b"interrupted by SIGTERM" in seen
            assert b"completed=2 failed=0 cancelled=0 indeterminate=2" in seen
            assert b"indeterminate: " + waiting_id + b" tk.fn" in seen
            output, _ = process.communicate(input=b"release\n", timeout=5)
            assert b"LATE CALL BLOCKED" in output, output.decode()
            assert process.returncode == 128 + signal.SIGTERM
        finally:
            if process.poll() is None:
                process.kill()


@pytest.mark.parametrize("durable", [False, True], ids=["inline", "durable"])
def test_fanout_runs_concurrently_orders_results_and_keeps_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    durable: bool,
) -> None:
    """Both SDK backends keep input order and report failed lanes without losing successful siblings."""
    monkeypatch.delenv(RUN_ID_ENV, raising=False)
    monkeypatch.delenv(AGENT_CLI_TOKEN_ENV, raising=False)
    barrier = threading.Barrier(2, timeout=10)
    finished = threading.Event()

    def first() -> int:
        barrier.wait()
        assert finished.wait(10)
        return 1

    def second() -> int:
        barrier.wait()
        finished.set()
        return 2

    def divide(n: int) -> int:
        return 12 // n

    with ExitStack() as stack:
        if durable:
            gateway = stack.enter_context(FakeWorkflowGateway(tmp_path / "capability"))
            sdk_env(monkeypatch, gateway)
            stack.enter_context(_workflow_lane())
        assert workflow.parallel([first, second], max_concurrent=2) == [1, 2]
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
    """A missing grant is unavailable, and neither backend exposes the other's exclusive helpers."""
    monkeypatch.delenv(RUN_ID_ENV, raising=False)
    monkeypatch.delenv(AGENT_CLI_TOKEN_ENV, raising=False)
    discovery = [
        workflow.list_tools,
        lambda: workflow.search_tools("calculate"),
        lambda: workflow.describe_tool("calculator", "calculate"),
    ]
    for call in (lambda: workflow.tool("calculator", "calculate"), lambda: workflow.shell("true"), *discovery):
        with pytest.raises(workflow.ToolError, match="no MindRoom tool bridge") as caught:
            call()
        assert caught.value.kind == "unavailable"
    monkeypatch.setenv(AGENT_CLI_TOKEN_ENV, "unused-grant")
    durable_only = [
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
    for durable_call in durable_only:
        with pytest.raises(workflow.WorkflowError, match="only available inside durable workflows"):
            durable_call()
    monkeypatch.setenv(RUN_ID_ENV, "durable-wins")
    monkeypatch.setenv(ENTRY_ENV, "workflow")
    with pytest.raises(workflow.WorkflowError, match="inside main"):
        workflow.tool("calculator", "calculate")
    for discover in discovery:
        with pytest.raises(workflow.WorkflowError, match="only available in inline Python or CLI"):
            discover()


def test_shell_without_a_final_exit_status_is_indeterminate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Durable tools ignore an inherited CLI grant; only a final shell exit becomes a ShellResult."""
    monkeypatch.setenv(AGENT_CLI_TOKEN_ENV, "unused-grant")
    with FakeWorkflowGateway(tmp_path / "capability") as gateway, _workflow_lane():
        sdk_env(monkeypatch, gateway)
        handoff = "Still running (PID 123).\nLog: .mindroom/shell/job.log"
        answers = iter(
            [{"rows": [1]}, {"exit_code": 7, "output": "warning"}, handoff, {"output": "not done"}],
        )
        gateway.respond = lambda _node: completed(next(answers))
        assert workflow.tool("data", "read_rows") == {"rows": [1]}
        assert workflow.shell("printf warning; exit 7") == workflow.ShellResult(ok=False, exit_code=7, output="warning")
        for details in (handoff, "not done"):
            with pytest.raises(workflow.ToolError, match="final exit status") as caught:
                workflow.shell("command")
            assert caught.value.kind == "indeterminate"
            assert details in str(caught.value)
