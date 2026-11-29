"""Replay proof belongs to the authored tool, not to its name."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.custom_tools.filesystem import FilesystemTools
from mindroom.llm.runs import ToolExecution
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.toolkits import adapt_toolkit

if TYPE_CHECKING:
    from pathlib import Path


def test_toolkit_read_only_default_and_method_override() -> None:
    """A method can override its toolkit's explicit proof; a read-looking name proves nothing."""

    class Reader(Toolkit):
        read_only = True

        @tool
        def lookup(self) -> str:
            return "value"

        @tool(read_only=False)
        def mark_read(self) -> str:
            return "marked"

    lookup, mark_read = adapt_toolkit(Reader()).functions
    assert lookup.read_only
    assert lookup.planned_execution("read", None).read_only
    assert not mark_read.read_only
    assert not mark_read.planned_execution("write", None).read_only


def test_filesystem_reads_opt_in_but_an_output_path_or_write_does_not(tmp_path: Path) -> None:
    """A tool that only reads cannot make that promise for a call that redirects its output."""
    tools = {function.name: function for function in adapt_toolkit(FilesystemTools(base_dir=str(tmp_path))).functions}
    assert {name for name, function in tools.items() if function.read_only} == {"read_file", "ls", "find_files", "grep"}
    read = tools["read_file"]
    args = {"path": "notes.txt"}
    assert read.planned_execution("read", args).read_only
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
