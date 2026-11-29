"""Replay proof belongs to the authored tool, not to its name."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import pytest

from mindroom.custom_tools.filesystem import FilesystemTools
from mindroom.custom_tools.script import ScriptTools
from mindroom.llm.runs import ToolExecution
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.invocation import ToolCallContext, run_tool_call
from mindroom.tool_system.output_files import ToolOutputFilePolicy, saved_output_envelope
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.skills import SkillsToolkit
from mindroom.tool_system.toolkits import adapt_toolkit, configure_toolkit_functions

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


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
    assert lookup.planned_execution("read", None).read_only
    assert not mark_read.planned_execution("write", None).read_only


def test_duckdb_connection_read_only_mode_does_not_prove_exports_are_safe() -> None:
    """A read-only database connection can still export files."""
    constructor = cast("Callable[..., Toolkit]", builtin_tool_registry().factory("duckdb")())
    export = next(
        function
        for function in adapt_toolkit(constructor(read_only=True)).functions
        if function.name == "duckdb_manage"
    )
    assert not export.planned_execution("export", {"action": "export_table", "table": "items"}).read_only


def test_reads_that_update_durable_state_do_not_provide_proof() -> None:
    """Reading a skill updates usage; reading script status can reconcile a live script."""
    (skill,) = adapt_toolkit(SkillsToolkit({}, workspace_roots={})).functions
    script = next(function for function in adapt_toolkit(ScriptTools()).functions if function.name == "script_read")
    assert not skill.planned_execution("skill", {"action": "instructions", "name": "lookup"}).read_only
    assert not script.planned_execution("status", {"action": "get", "run_id": "example"}).read_only


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["sync_read", "async_read"])
async def test_large_replay_safe_result_can_only_write_with_explicit_output_path(tmp_path: Path, name: str) -> None:
    """The proof persisted before a read stays valid even if the process dies as output is returned."""
    payload = "x" * 4096

    @tool(read_only=True)
    def sync_read() -> str:
        return payload

    @tool(read_only=True)
    async def async_read() -> str:
        return payload

    @tool
    def ordinary_call() -> str:
        return payload

    toolkit = Toolkit(tools=[sync_read, async_read, ordinary_call])
    configure_toolkit_functions(toolkit, output_files=ToolOutputFilePolicy(tmp_path, auto_save_threshold_bytes=128))
    functions = {function.name: function for function in adapt_toolkit(toolkit).functions}
    context = ToolCallContext(run_id="run", session_id="session", user_id="user", call_id="read")
    read = functions[name]
    planned = read.planned_execution("read", {})
    assert planned.to_dict()["read_only"] is True
    result = await run_tool_call(read, {}, context, middleware=())
    assert result.value == payload
    assert list(tmp_path.iterdir()) == []

    redirect = {"mindroom_output_path": "read.txt"}
    assert not read.planned_execution("redirect", redirect).read_only
    result = await run_tool_call(read, redirect, context, middleware=())
    assert saved_output_envelope(result.value) is not None
    assert (tmp_path / "read.txt").read_text() == payload

    ordinary = await run_tool_call(functions["ordinary_call"], {}, context, middleware=())
    receipt = saved_output_envelope(ordinary.value)
    assert receipt is not None
    facts = receipt["mindroom_tool_output"]
    assert isinstance(facts, dict)
    assert facts["auto_saved"] is True


def test_filesystem_reads_opt_in_but_an_output_path_or_write_does_not(tmp_path: Path) -> None:
    """A tool that only reads cannot make that promise for a call that redirects its output."""
    tools = {function.name: function for function in adapt_toolkit(FilesystemTools(base_dir=str(tmp_path))).functions}
    assert {name for name, function in tools.items() if function.read_only} == {"read_file", "ls", "find_files", "grep"}
    read = tools["read_file"]
    args = {"path": "notes.txt"}
    assert read.planned_execution("read", args).read_only
    assert read.planned_execution("blank", {**args, "mindroom_output_path": "  "}).read_only
    assert not read.planned_execution("redirect", {**args, "mindroom_output_path": "copy.txt"}).read_only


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
