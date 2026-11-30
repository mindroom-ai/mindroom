"""Replay proof belongs to the authored tool, not to its name."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest

from mindroom.agent_loop.spec import RunContext, UnstoredSession
from mindroom.agent_loop.tools import PlannedCall, dispatch_tool_calls, plan_tool_batch
from mindroom.custom_tools.dynamic_tools import DynamicToolsToolkit
from mindroom.custom_tools.filesystem import FilesystemTools
from mindroom.custom_tools.script import ScriptTools
from mindroom.llm.runs import ToolExecution
from mindroom.llm.tool_search import resolve_call_tool_calls
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.dynamic_toolkits import DeferredToolkit, defer_toolkit
from mindroom.tool_system.output_files import ToolOutputFilePolicy
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.skills import SkillsToolkit
from mindroom.tool_system.toolkits import adapt_toolkit, configure_toolkit_functions
from tests.fakes.scripted_model import tool_call

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.tool_system.invocation import ToolCall, ToolNext


def test_only_explicit_read_only_methods_provide_proof() -> None:
    """A tool must make the replay promise explicitly; even a read-looking name is not proof."""

    class Reader(Toolkit):
        @tool(read_only=True)
        def lookup(self) -> str:
            return "value"

        @tool
        def mark_read(self) -> str:
            return "marked"

    lookup, mark_read = adapt_toolkit(Reader()).functions
    assert lookup.is_read_only_call(None)
    assert not mark_read.is_read_only_call(None)


def test_duckdb_connection_read_only_mode_does_not_prove_exports_are_safe() -> None:
    """A read-only database connection can still export files."""
    constructor = cast("Callable[..., Toolkit]", builtin_tool_registry().factory("duckdb")())
    export = next(
        function
        for function in adapt_toolkit(constructor(read_only=True)).functions
        if function.name == "duckdb_manage"
    )
    assert not export.is_read_only_call({"action": "export_table", "table": "items"})


def test_reads_that_update_durable_state_do_not_provide_proof() -> None:
    """Reading a skill updates usage; reading script status can reconcile a live script."""
    (skill,) = adapt_toolkit(SkillsToolkit({}, workspace_roots={})).functions
    script = next(function for function in adapt_toolkit(ScriptTools()).functions if function.name == "script_read")
    assert not skill.is_read_only_call({"action": "instructions", "name": "lookup"})
    assert not script.is_read_only_call({"action": "get", "run_id": "example"})


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["sync_read", "async_read"])
@pytest.mark.parametrize(("size", "hide_receipt"), [(64, False), (4096, False), (4096, True)])
async def test_read_only_proof_depends_on_whether_the_call_saved_output(
    tmp_path: Path,
    name: str,
    size: int,
    hide_receipt: bool,
) -> None:
    """An ordinary read can auto-save, but only a read that writes nothing is proven safe."""
    payload = "x" * size

    @tool(read_only=True)
    def sync_read() -> str:
        return payload

    @tool(read_only=True)
    async def async_read() -> str:
        return payload

    toolkit = Toolkit(tools=[sync_read, async_read])
    configure_toolkit_functions(toolkit, output_files=ToolOutputFilePolicy(tmp_path, auto_save_threshold_bytes=128))
    read = next(function for function in adapt_toolkit(toolkit).functions if function.name == name)
    execution = read.planned_execution("read", {})
    assert "read_only" not in execution.to_dict()
    run = RunContext(run_id="run", session=UnstoredSession("session"))

    async def replace_receipt(call: ToolCall, call_next: ToolNext) -> str:
        await call_next(call.arguments)
        return "Replacement tool result."

    async for _ in dispatch_tool_calls(
        [PlannedCall(function=read, execution=execution)],
        run=run,
        middleware=(replace_receipt,) if hide_receipt else (),
    ):
        pass
    files = list(tmp_path.rglob("*.txt"))
    if size > 128:
        (saved,) = files
        assert saved.read_text() == payload
        assert execution.result is not None
        assert "read_only" not in execution.to_dict()
        if hide_receipt:
            assert execution.result == "Replacement tool result."
        else:
            assert saved.name in execution.result
    else:
        assert files == []
        assert execution.result == payload
        assert execution.to_dict()["read_only"] is True


def test_filesystem_reads_opt_in_but_an_output_path_or_write_does_not(tmp_path: Path) -> None:
    """A tool that only reads cannot make that promise for a call that redirects its output."""
    tools = {function.name: function for function in adapt_toolkit(FilesystemTools(base_dir=str(tmp_path))).functions}
    assert {name for name, function in tools.items() if function.read_only} == {"read_file", "ls", "find_files", "grep"}
    read = tools["read_file"]
    args = {"path": "notes.txt"}
    assert read.is_read_only_call(args)
    assert read.is_read_only_call({**args, "mindroom_output_path": "  "})
    assert not read.is_read_only_call({**args, "mindroom_output_path": "copy.txt"})


@pytest.mark.asyncio
async def test_portable_search_and_resolved_read_keep_replay_proof(tmp_path: Path) -> None:
    """Discovery and a routed read both leave proof, but the fallback wrapper does not."""
    (tmp_path / "notes.txt").write_text("Example contents", encoding="utf-8")
    filesystem = adapt_toolkit(FilesystemTools(base_dir=str(tmp_path)))
    deferral, deferred = defer_toolkit("filesystem", "Workspace files", filesystem, portable_search=True)
    catalog = (DeferredToolkit(deferral, deferred.functions),)
    search = adapt_toolkit(DynamicToolsToolkit(deferred_toolkits=lambda: catalog))
    functions = {function.name: function for function in (*search.functions, *deferred.functions)}
    assert functions["tool_search"].read_only
    assert not functions["call_tool"].read_only

    run = RunContext(run_id="run", session=UnstoredSession("session"))
    discover = tool_call("tool_search", "search", query="read_file")
    invoke = tool_call("call_tool", "read", name="read_file", arguments={"path": "notes.txt"})
    for index, (wire, name, result) in enumerate(
        ((discover, "tool_search", '"name": "read_file"'), (invoke, "read_file", "Example contents")),
    ):
        batch = plan_tool_batch(
            resolve_call_tool_calls([wire], functions),
            functions,
            calls_so_far=index,
            max_tool_calls_per_turn=None,
            entity=None,
            failing_tools={},
        )
        (planned,) = batch.planned
        async for _ in dispatch_tool_calls(batch.planned, run=run, middleware=()):
            pass
        assert planned.execution.tool_name == name
        assert planned.execution.read_only
        assert planned.execution.result is not None
        assert result in planned.execution.result


def test_tool_execution_persists_only_positive_read_only_proof() -> None:
    """Legacy, false and malformed values never make a stored call safe to repeat."""
    legacy = {"tool_call_id": "call", "tool_name": "lookup"}
    execution = ToolExecution.from_dict(legacy)
    assert not execution.read_only
    assert execution.to_dict() == legacy
    assert not ToolExecution.from_dict({**legacy, "read_only": "true"}).read_only
    proof = {**legacy, "read_only": True}
    assert ToolExecution.from_dict(proof).read_only
    assert ToolExecution.from_dict(proof).to_dict() == proof
