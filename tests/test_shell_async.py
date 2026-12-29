"""Tests for async shell execution and timeout termination."""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import shlex
import shutil
import signal
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from mindroom.agent_cli_launchers import append_agent_cli_path
from mindroom.config.runtime import validate_config_with_runtime
from mindroom.constants import (
    REDACTION_MAX_TEXT_INPUT_CHARS,
    RuntimePaths,
    resolve_runtime_paths,
    workspace_home_identity_env,
)
from mindroom.path_confinement import MAX_READ_BYTES, sweep_generated_output
from mindroom.redaction import REDACTED
from mindroom.shell.background_log import BackgroundLogPolicy, BackgroundLogWriter
from mindroom.shell.background_scope import shell_background_scope
from mindroom.shell.environment import _workspace_home_contract_env_from_process_env, shell_subprocess_env
from mindroom.shell.output import (
    _CAPPED_STREAM_BURST_READS,
    _MAX_OUTPUT_BYTES,
    _MAX_PROGRESS_REPORT_CHARS,
    ShellOutputBuffer,
    ShellOutputProgress,
    SpoolStream,
    _pace_capped_stream,
    drain_text_stream,
    format_auto_background_message,
)
from mindroom.shell.output_capture import ShellOutputSpill, ShellSpillPolicy
from mindroom.shell.policy import shell_request_budget_seconds
from mindroom.shell.process import ManagedProcess
from mindroom.shell.registry import BackgroundProcess, ProcessRegistry
from mindroom.shell.runner import run_foreground
from mindroom.shell.supervisor import bind_shell_dispatch_context
from mindroom.tool_jobs.control import JobControl, job_control_context
from mindroom.tool_system.invocation import ToolCallContext, execute_tool_call
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.output_files import (
    ToolOutputFileHandled,
    ToolOutputFilePolicy,
    _active_output_request,
    prepare_tool_output_file,
    with_output_files,
)
from mindroom.tool_system.progress import shown_progress, structured_tool_result, tool_progress_reporter
from mindroom.tool_system.registry import builtin_tool_registry
from mindroom.tool_system.tool_environment import ToolEnvironment, collected_tool_environment, shell_scratch_scope
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tool_system.toolkits import toolkit_function
from mindroom.tools.shell import (
    _shell_output_policies,
    shell_tools,
)
from tests.process_helpers import assert_linux_pid_not_running, fork_child_holding_stdio_script

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.authoring import Toolkit
    from mindroom.tool_system.tool_function import ToolFunction


def _make_runtime_paths(tmp_path: Path, *, process_env: dict[str, str] | None = None) -> RuntimePaths:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("", encoding="utf-8")
    return resolve_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={} if process_env is None else process_env,
    )


def _get_toolkit(tmp_path: Path) -> Toolkit:
    runtime_paths = _make_runtime_paths(tmp_path)
    return get_tool_by_name(
        "shell",
        runtime_paths,
        runs_in_worker=False,
        worker_target=None,
        tools=builtin_tool_registry(),
    )


def _shell_for_config(tmp_path: Path, defaults: dict[str, object]) -> Toolkit:
    """Build the shell for a config with these ``defaults``, placed where the sandbox settings place it."""
    runtime_paths = _make_runtime_paths(tmp_path)
    config = validate_config_with_runtime({"defaults": defaults}, runtime_paths)
    return get_tool_by_name(
        "shell",
        runtime_paths,
        runtime_config=config,
        worker_target=None,
        tools=builtin_tool_registry(),
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_shell_refusal")
@pytest.mark.parametrize("defaults", [{}, {"allow_shell_without_worker": False}], ids=["unset", "off"])
async def test_shell_without_a_worker_refuses_each_command(tmp_path: Path, defaults: dict[str, object]) -> None:
    """Without a worker, and without the setting that allows it, a command never runs in MindRoom's process."""
    marker = tmp_path / "ran"
    tool = _shell_for_config(tmp_path, defaults)

    result = await tool.functions["run_shell_command"](["touch", str(marker)])

    assert result == ToolOutcome(
        content=(
            "Error: Shell commands run only in a worker, and this agent's shell runs in MindRoom's own process. "
            "Route `shell` to a worker, or set `defaults.allow_shell_without_worker: true` in config.yaml to run them here."
        ),
        is_error=True,
    )
    assert not marker.exists()


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_shell_refusal")
async def test_shell_without_a_worker_runs_commands_when_the_config_allows_it(tmp_path: Path) -> None:
    """`defaults.allow_shell_without_worker: true` lets the shell run commands in MindRoom's process."""
    marker = tmp_path / "ran"
    tool = _shell_for_config(tmp_path, {"allow_shell_without_worker": True})

    result = await tool.functions["run_shell_command"](f"touch {marker} && echo ran-here")

    assert result == "ran-here"
    assert marker.exists()


async def _wait_for_pid_file(pid_file: Path) -> int:
    last_text: str | None = None
    for _ in range(50):
        if pid_file.exists():
            last_text = pid_file.read_text(encoding="utf-8").strip()
            if last_text:
                return int(last_text)
        await asyncio.sleep(0.05)
    message = f"PID file was not written: {pid_file}" if last_text is None else f"PID file was empty: {pid_file}"
    raise AssertionError(message)


async def _stop_recorded_child(pid: int, stop_file: Path) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.kill(pid, signal.SIGTERM)

    for _ in range(20):
        if stop_file.exists():
            return
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.05)

    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.kill(pid, signal.SIGKILL)

    for _ in range(20):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        await asyncio.sleep(0.05)

    message = f"Child process {pid} did not stop"
    raise AssertionError(message)


def _get_run_shell_command_function(tool: Toolkit) -> ToolFunction:
    function = toolkit_function(tool, "run_shell_command")
    assert function is not None
    return function


# ---------------------------------------------------------------------------
# run_shell_command
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_run_shell_command_returns_output(tmp_path: Path) -> None:
    """Fast command should return stdout directly."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint(["echo", "hello world"])
    assert result == "hello world"


@pytest.mark.asyncio
async def test_run_shell_command_bash_echo_returns_output(tmp_path: Path) -> None:
    """Normal shell output should still be returned."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint(["bash", "-lc", "echo hello"])
    assert result == "hello"


@pytest.mark.asyncio
async def test_run_shell_command_accepts_shell_command_string(tmp_path: Path) -> None:
    """Natural shell command strings should execute through bash."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint("echo $HOME")
    assert result
    assert not result.startswith("Error:")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        "if shopt -q login_shell; then echo login; else echo plain; fi",
        ["if shopt -q login_shell; then echo login; else echo plain; fi"],
    ],
)
async def test_implicit_shell_does_not_run_login_startup(tmp_path: Path, command: str | list[str]) -> None:
    """Ordinary commands must not pay for or acquire side effects from login profiles."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]
    assert await entrypoint(command) == "plain"


@pytest.mark.asyncio
async def test_explicit_login_shell_remains_available(tmp_path: Path) -> None:
    """Callers opting into login initialization still get it."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]
    assert await entrypoint(["bash", "-lc", "shopt -q login_shell && echo login"]) == "login"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("[ 1 -eq 1 ] && echo ok", "ok"),
        ("{ echo ok; }", "ok"),
    ],
)
async def test_run_shell_command_accepts_bracketed_shell_command_strings(
    tmp_path: Path,
    command: str,
    expected: str,
) -> None:
    """Shell grammar that starts with JSON-like characters should still execute through bash."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint(command)
    assert result == expected


@pytest.mark.asyncio
async def test_run_shell_command_accepts_single_item_shell_command_line(tmp_path: Path) -> None:
    """LLMs often send one shell command line inside the argv array."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint(["printf '%s' ok"])
    assert result == "ok"


def test_run_shell_command_schema_accepts_string_or_string_array(tmp_path: Path) -> None:
    """Even with workers available, the ordinary schema explains command forms without asking where to run."""
    tool = shell_tools()(runtime_paths=_make_runtime_paths(tmp_path), named_workers=True)
    assert toolkit_function(tool, "run_worker_command") is not None
    parameters = _get_run_shell_command_function(tool).parameters
    properties = parameters["properties"]
    args_schema = properties["args"]

    assert list(properties) == ["args", "tail", "kill_after", "workdir"]
    assert properties["workdir"]["type"] == "string"
    assert parameters["required"] == ["args"]
    assert parameters["additionalProperties"] is False
    assert args_schema["anyOf"] == [
        {"type": "string"},
        {"type": "array", "items": {"type": "string"}},
    ]
    assert all(detail in args_schema["description"] for detail in ("pipes", "redirects", "argv list"))


@pytest.mark.asyncio
async def test_run_shell_command_parses_json_string_args(tmp_path: Path) -> None:
    """JSON-stringified args should be parsed into a shell argv list."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint('["echo", "hello world"]')
    assert result == "hello world"


@pytest.mark.asyncio
async def test_run_shell_command_parses_single_item_json_args(tmp_path: Path) -> None:
    """A single command item in JSON string form should execute normally."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint('["ls"]')
    assert result
    assert not result.startswith("Error:")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args",
    [
        '["echo",',
        '{"cmd": "ls"}',
        "",
        "   ",
        '["echo", 42]',
        '["bash", ["-c", "ls"]]',
        '["echo", {"x": 1}]',
    ],
)
async def test_run_shell_command_rejects_invalid_stringified_args(tmp_path: Path, args: str) -> None:
    """Malformed, blank, or non-flat stringified args return a validation error instead of raising."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint(args)
    assert isinstance(result, ToolOutcome)
    assert result.is_error
    assert result.content.startswith("Error:")
    assert "'args' must be a shell command string or a flat list of strings" in result.content


@pytest.mark.asyncio
async def test_run_shell_command_empty_json_list_uses_existing_empty_behavior(tmp_path: Path) -> None:
    """An empty JSON list should fall through to the existing subprocess error path."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint("[]")
    assert isinstance(result, ToolOutcome)
    assert result.is_error
    assert result.content.startswith("Error:")


@pytest.mark.asyncio
async def test_run_shell_command_returns_error_on_nonzero_exit(tmp_path: Path) -> None:
    """Non-zero exit should return its exit code and stderr."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint(["bash", "-c", "echo oops >&2; exit 1"])
    assert result == ToolOutcome(content="Exit code 1\nStderr:\noops", is_error=True, counts_as_tool_failure=False)


@pytest.mark.asyncio
async def test_run_shell_command_preserves_stdout_receipt_on_nonzero_exit(tmp_path: Path) -> None:
    """A nonterminal CLI receipt on stdout must retain its continuation handle."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint(["bash", "-c", 'printf \'{"status":"queued","call_id":"call-1"}\'; exit 3'])

    assert result == ToolOutcome(
        content='Exit code 3\nOutput:\n{"status":"queued","call_id":"call-1"}',
        is_error=True,
        counts_as_tool_failure=False,
    )


@pytest.mark.asyncio
async def test_run_shell_command_preserves_both_failure_streams(tmp_path: Path) -> None:
    """Useful stdout must not displace the existing stderr failure detail."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint(["bash", "-c", "printf receipt; printf warning >&2; exit 3"])

    assert result == ToolOutcome(
        content="Exit code 3\nOutput:\nreceipt\nStderr:\nwarning",
        is_error=True,
        counts_as_tool_failure=False,
    )


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
async def test_run_shell_command_returns_after_foreground_exit_with_inherited_pipe_child(tmp_path: Path) -> None:
    """Regression: tmux/auth helpers/watchers/daemons can inherit pipes after foreground exit."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    pid_file = tmp_path / "child.pid"
    stop_file = tmp_path / "child.stopped"
    command = [sys.executable, "-c", fork_child_holding_stdio_script(), str(pid_file), str(stop_file)]
    started = time.perf_counter()
    task = asyncio.create_task(entrypoint(command, kill_after=10))
    child_pid: int | None = None

    try:
        child_pid = await _wait_for_pid_file(pid_file)
        result = await asyncio.wait_for(task, timeout=2)
    finally:
        if child_pid is not None:
            await _stop_recorded_child(child_pid, stop_file)
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    elapsed = time.perf_counter() - started
    assert elapsed < 2
    assert result == ""


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
async def test_run_shell_command_nonzero_foreground_exit_with_inherited_pipe_child(tmp_path: Path) -> None:
    """Nonzero foreground exit should return buffered stderr without waiting for descendant EOF."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    pid_file = tmp_path / "child-error.pid"
    stop_file = tmp_path / "child-error.stopped"
    command = [
        sys.executable,
        "-c",
        fork_child_holding_stdio_script(parent_stderr="foreground failed\n", parent_exit_code=7),
        str(pid_file),
        str(stop_file),
    ]
    started = time.perf_counter()
    task = asyncio.create_task(entrypoint(command, kill_after=10))
    child_pid: int | None = None

    try:
        child_pid = await _wait_for_pid_file(pid_file)
        result = await asyncio.wait_for(task, timeout=2)
    finally:
        if child_pid is not None:
            await _stop_recorded_child(child_pid, stop_file)
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    elapsed = time.perf_counter() - started
    assert elapsed < 2
    assert result == ToolOutcome(
        content="Exit code 7\nStderr:\nforeground failed",
        is_error=True,
        counts_as_tool_failure=False,
    )


@pytest.mark.asyncio
async def test_run_shell_command_tail_parameter(tmp_path: Path) -> None:
    """Only the last N lines are returned, after a notice of how many it cut; uncut output has no notice."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint("seq 1 20", tail=3)
    assert result.splitlines() == [
        "[Showing the last 3 of 20 lines. Pass a larger tail, or narrow the command.]",
        "18",
        "19",
        "20",
    ]
    assert await entrypoint("seq 1 20", tail=20) == "\n".join(str(number) for number in range(1, 21))


@pytest.mark.asyncio
async def test_run_shell_command_keeps_stderr_on_success(tmp_path: Path) -> None:
    """A command that succeeds returns its stderr after its stdout, under the same tail rule."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    assert await entrypoint("echo out; echo warn >&2") == "out\nStderr:\nwarn"
    # The notice of a cut leads the result even when only stderr was cut, and names the stream.
    assert await entrypoint("seq 1 5 >&2", tail=2) == (
        "[Showing the last 2 of 5 stderr lines. Pass a larger tail, or narrow the command.]\nStderr:\n4\n5"
    )


def test_a_tail_cut_of_byte_capped_output_gives_one_notice() -> None:
    """Output cut by both the byte cap and ``tail`` says so in one notice, counting every line printed."""
    buffer = ShellOutputBuffer(max_bytes=12)
    buffer.append("1\n2\n3\n4\n5\n6\n7\n8\n")

    assert buffer.render(tail=2) == (
        "[Showing the last 2 of 8 lines; output truncated to the last 12 bytes. "
        "Redirect command output to a file for complete results.]\n7\n8"
    )


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
def test_a_notice_counts_blank_lines_and_a_missing_final_newline_alike(newline: str) -> None:
    """A blank last line counts as a line with LF as with CRLF; uncut output keeps its old form."""
    buffer = ShellOutputBuffer()
    buffer.append(f"a{newline}b{newline}{newline}")
    unterminated = ShellOutputBuffer()
    unterminated.append(f"a{newline}b")

    # The one line shown is the blank one, which holds a carriage return when the command ended lines with CRLF.
    assert buffer.render(tail=1) == "[Showing the last 1 of 3 lines. Pass a larger tail, or narrow the command.]" + (
        "\n\r" if newline == "\r\n" else ""
    )
    assert len(buffer) == 3
    assert buffer.render() == f"a{newline}b{newline}{newline}".rstrip("\n")
    assert unterminated.render(tail=1).splitlines() == [
        "[Showing the last 1 of 2 lines. Pass a larger tail, or narrow the command.]",
        "b",
    ]


@pytest.mark.asyncio
async def test_run_shell_command_keeps_blank_stderr_and_trims_only_whole_stdout(tmp_path: Path) -> None:
    """Stderr that holds only blank lines keeps its section, with LF as with CRLF; whole stdout is as it always was."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]
    notice = "[Showing the last 1 of 2 stderr lines. Pass a larger tail, or narrow the command.]"

    assert await entrypoint("echo out; echo >&2") == "out\nStderr:\n"
    assert await entrypoint("echo >&2; exit 1") == ToolOutcome(
        content="Exit code 1\nStderr:\n",
        is_error=True,
        counts_as_tool_failure=False,
    )
    assert await entrypoint(r"printf 'a\n\n' >&2", tail=1) == f"{notice}\nStderr:\n"
    assert await entrypoint(r"printf 'a\r\n\r\n' >&2", tail=1) == f"{notice}\nStderr:\n\r"
    assert await entrypoint(r"printf 'a\n\n\n'") == "a"
    assert await entrypoint("echo") == ""


def test_the_line_cap_keeps_line_boundaries_across_appends() -> None:
    """Trimming to the line cap keeps the newline before the next append, and the notice names the cap."""
    buffer = ShellOutputBuffer(max_lines=2)
    buffer.append("1\n2\n3\n")
    buffer.append("4\n")

    assert buffer.render() == (
        "[Showing the last 2 of 4 lines; output truncated to the last 2 lines. "
        "Redirect command output to a file for complete results.]\n3\n4"
    )


@pytest.mark.asyncio
async def test_run_shell_command_truncates_large_output_by_bytes(tmp_path: Path) -> None:
    """A small line count with very large lines should not return an unbounded result."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    script = "for i in range(120): print(f'{i:03d}:' + 'x' * 1000)"
    result = await entrypoint([sys.executable, "-c", script], tail=120)

    assert result.startswith("[Showing the last ")
    assert " of 120 lines; output truncated to the last 51200 bytes." in result
    assert "119:" in result
    assert "000:" not in result
    assert len(result.encode("utf-8")) <= _MAX_OUTPUT_BYTES + 200


@pytest.mark.asyncio
async def test_run_shell_command_truncates_large_stderr_by_bytes(tmp_path: Path) -> None:
    """Large stderr from failed commands should be byte-capped too."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    script = "import sys\nfor i in range(120): print(f'{i:03d}:' + 'x' * 1000, file=sys.stderr)\nsys.exit(1)\n"
    result = await entrypoint([sys.executable, "-c", script])

    assert isinstance(result, ToolOutcome)
    assert result.is_error
    assert result.content.startswith("Exit code 1\nStderr:\n[Showing the last ")
    assert " of 120 lines; output truncated to the last 51200 bytes." in result.content
    assert "119:" in result.content
    assert "000:" not in result.content
    assert len(result.content.encode("utf-8")) <= _MAX_OUTPUT_BYTES + 200


@pytest.mark.asyncio
async def test_run_shell_command_truncates_many_short_lines_by_rendered_bytes(tmp_path: Path) -> None:
    """Rendered newline separators should be included in the output byte cap."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    script = "for _ in range(10000): print('xxxxxx')"
    result = await entrypoint([sys.executable, "-c", script], tail=10000)

    assert result.startswith("[Showing the last ")
    assert " of 10000 lines; output truncated to the last 51200 bytes." in result
    assert len(result.encode("utf-8")) <= _MAX_OUTPUT_BYTES + 200


@pytest.mark.asyncio
async def test_run_shell_command_truncates_oversized_single_stdout_line(tmp_path: Path) -> None:
    """Output without newlines should still be retained and byte-capped."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint([sys.executable, "-c", "import sys; sys.stdout.write('A' * 100000)"])

    assert result.startswith("[Output truncated to the last")
    assert "A" * 100 in result
    assert len(result.encode("utf-8")) <= _MAX_OUTPUT_BYTES + 200


@pytest.mark.asyncio
async def test_run_shell_command_truncates_oversized_single_stderr_line(tmp_path: Path) -> None:
    """Oversized stderr lines should be surfaced instead of skipped."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint(
        [sys.executable, "-c", "import sys; sys.stderr.write('B' * 100000); sys.exit(1)"],
    )

    assert isinstance(result, ToolOutcome)
    assert result.is_error
    assert result.content.startswith("Exit code 1\nStderr:\n[Output truncated to the last")
    assert "B" * 100 in result.content
    assert len(result.content.encode("utf-8")) <= _MAX_OUTPUT_BYTES + 200


@pytest.mark.asyncio
async def test_run_shell_command_error_on_bad_command(tmp_path: Path) -> None:
    """Non-existent command should return an error."""
    tool = _get_toolkit(tmp_path)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint(["__nonexistent_command_xyz__"])
    assert isinstance(result, ToolOutcome)
    assert result.is_error
    assert result.content.startswith("Error:")


@pytest.mark.asyncio
async def test_run_shell_command_respects_base_dir(tmp_path: Path) -> None:
    """Shell should execute in base_dir when configured."""
    runtime_paths = _make_runtime_paths(tmp_path)
    tool = get_tool_by_name(
        "shell",
        runtime_paths,
        runs_in_worker=False,
        worker_target=None,
        tool_init_overrides={"base_dir": str(tmp_path)},
        tools=builtin_tool_registry(),
    )
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint(["pwd"])
    assert result == str(tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("absolute", [False, True], ids=["relative", "absolute-outside"])
async def test_run_shell_command_workdir_changes_only_the_command_cwd(tmp_path: Path, absolute: bool) -> None:
    """Paths may be outside the workspace and do not change where workspace files are found."""
    workspace = tmp_path / "workspace"
    target = tmp_path / "elsewhere" if absolute else workspace / " build "
    workspace.mkdir()
    target.mkdir()
    tool = shell_tools()(base_dir=workspace, runtime_paths=_make_runtime_paths(tmp_path), allow_without_worker=True)
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint(
        'printf "%s|%s" "$PWD" "$MINDROOM_AGENT_WORKSPACE"',
        kill_after=5,
        workdir=str(target) if absolute else target.name,
    )

    assert result == f"{target.resolve()}|{workspace.resolve()}"
    assert await entrypoint(["pwd", "-P"], kill_after=5) == str(workspace.resolve())


@pytest.mark.asyncio
async def test_run_shell_command_relative_workdir_without_base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a base directory, resolve relative to the process CWD, and leave other tilde forms literal."""
    target = tmp_path / "~local"
    target.mkdir()
    entrypoint = _get_toolkit(tmp_path).functions["run_shell_command"]
    monkeypatch.chdir(tmp_path)

    assert await entrypoint(["pwd", "-P"], kill_after=5, workdir=target.name) == str(target.resolve())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workdir", "home_source", "subdir"),
    [("~", "configured", ""), ("~/~", "call", "~"), ("~// build ", "call", " build "), ("~", "ambient", "")],
    ids=["configured-home", "call-home-literal-tilde", "call-home-extra-slash-and-spaces", "fallback-home"],
)
async def test_run_shell_command_workdir_uses_final_home(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workdir: str,
    home_source: str,
    subdir: str,
) -> None:
    """Tilde expansion follows the final subprocess HOME, not the config or ambient value in isolation."""
    target = tmp_path / home_source / subdir
    target.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "ambient"))
    paths = _make_runtime_paths(tmp_path, process_env={"HOME": str(tmp_path / "configured")})
    tool = shell_tools()(base_dir=tmp_path, runtime_paths=paths, allow_without_worker=True)
    call_changes = {"configured": {}, "call": {"HOME": str(tmp_path / "call")}, "ambient": {"HOME": None}}

    with collected_tool_environment(ToolEnvironment(values=call_changes[home_source])):
        result = await tool.functions["run_shell_command"](["pwd", "-P"], kill_after=5, workdir=workdir)

    assert result == str(target.resolve())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("workdir", "args", "reason"),
    [
        ("", "pwd", "non-blank"),
        (" \t", "pwd", "non-blank"),
        ("path\0suffix", "pwd", "NUL"),
        ("missing", "pwd", "cannot use workdir 'missing'"),
        ("regular-file", "pwd", "not a directory"),
        ("unsearchable", "pwd", "not searchable"),
        (None, '["pwd", 42]', "must be a shell command string or a flat list"),
    ],
)
async def test_invalid_command_launch_does_not_install_launchers_or_spawn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workdir: str | None,
    args: str,
    reason: str,
) -> None:
    """Neither launch path prepares runner CLI launchers while refusing a call."""
    (tmp_path / "regular-file").touch()
    blocked = tmp_path.resolve() / "unsearchable"
    blocked.mkdir()
    access = os.access
    monkeypatch.setattr(os, "access", lambda path, mode: (path, mode) != (blocked, os.X_OK) and access(path, mode))
    paths = _make_runtime_paths(tmp_path, process_env={"PATH": os.defpath})
    tool = shell_tools()(base_dir=tmp_path, runtime_paths=paths, allow_without_worker=True, in_sandbox_request=True)
    launcher_dir = paths.storage_root / "agent_cli_bin"

    with patch.object(type(tool), "_command_runner") as runner, structured_tool_result() as metadata:
        result = await tool.functions["run_shell_command"](args, kill_after=5, workdir=workdir)

    assert isinstance(result, ToolOutcome)
    assert result.is_error
    assert result.content.startswith("Error:")
    assert reason in result.content
    assert metadata == {"not_started": True}
    runner.assert_not_called()
    assert not launcher_dir.exists()
    with pytest.raises(ValueError, match=reason):
        tool.command_launch(args, kill_after=5, workdir=workdir, process_environ=None)
    assert not launcher_dir.exists()


@pytest.mark.asyncio
async def test_worker_shell_reports_off_loop_launcher_failure(tmp_path: Path) -> None:
    """A storage path blocked by a regular file prevents spawn and reports not_started."""
    paths = _make_runtime_paths(tmp_path, process_env={"PATH": os.defpath})
    paths.storage_root.touch()
    tool = shell_tools()(base_dir=tmp_path, runtime_paths=paths, allow_without_worker=True, in_sandbox_request=True)
    loop_thread = threading.get_ident()

    def append_off_loop(storage_root: Path, path: str) -> str:
        assert threading.get_ident() != loop_thread
        return append_agent_cli_path(storage_root, path)

    with (
        patch("mindroom.tools.shell.append_agent_cli_path", side_effect=append_off_loop) as launcher,
        patch.object(type(tool), "_command_runner") as runner,
        structured_tool_result() as metadata,
    ):
        result = await tool.functions["run_shell_command"]("pwd")

    assert isinstance(result, ToolOutcome)
    assert result.is_error
    assert metadata == {"not_started": True}
    assert "agent_cli_bin" in result.content
    launcher.assert_called_once()
    runner.assert_not_called()


# ---------------------------------------------------------------------------
# Tool registration
# ---------------------------------------------------------------------------


def test_shell_registers_only_run_shell_command(tmp_path: Path) -> None:
    """A job is how a long command runs in the background, so the shell has no handle functions."""
    tool = _get_toolkit(tmp_path)

    assert list(tool.functions) == ["run_shell_command"]


def test_shell_disabled_registers_no_tools(tmp_path: Path) -> None:
    """Shell toolkit with enable_run_shell_command=False should have no tools."""
    runtime_paths = _make_runtime_paths(tmp_path)

    cls = shell_tools()
    toolkit = cls(enable_run_shell_command=False, runtime_paths=runtime_paths)
    assert toolkit.functions == {}


# ---------------------------------------------------------------------------
# Env passthrough
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("escalate", [False, True], ids=["normal", "escalation"])
@pytest.mark.parametrize("cancel", [False, True], ids=["complete", "cancel"])
async def test_foreground_shell_scratch_preparation_off_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    escalate: bool,
    cancel: bool,
) -> None:
    """Scratch creation leaves the loop free, preserves call context, and finishes before cancellation escapes."""
    tool = shell_tools()(
        base_dir=tmp_path,
        runtime_paths=_make_runtime_paths(tmp_path),
        allow_without_worker=True,
        local_sandbox="read_only" if escalate else "off",
    )
    name = "run_unsandboxed_shell_command" if escalate else "run_shell_command"
    kwargs = {"justification": "Test host execution"} if escalate else {}
    scratch = tmp_path / "scratch"
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered: asyncio.Future[bool] = loop.create_future()
    release = threading.Event()
    mkdir = Path.mkdir

    def paused_mkdir(path: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False) -> None:
        if path == scratch:
            off_loop = threading.get_ident() != loop_thread
            loop.call_soon_threadsafe(entered.set_result, off_loop)
            # Fail directly on the old path rather than blocking the test driver.
            if off_loop:
                assert release.wait(timeout=10)
        mkdir(path, mode=mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, "mkdir", paused_mkdir)
    command = r'''printf '%s\n%s' "$TMPDIR" "$FOREGROUND_TEST_OVERLAY"'''
    with (
        shell_scratch_scope(scratch),
        collected_tool_environment(ToolEnvironment(values={"FOREGROUND_TEST_OVERLAY": "synthetic"})),
        patch.object(ManagedProcess, "spawn", wraps=ManagedProcess.spawn) as spawn,
    ):
        task = asyncio.create_task(tool.functions[name](command, kill_after=5, **kwargs))
        try:
            assert await asyncio.wait_for(asyncio.shield(entered), timeout=5), "scratch mkdir ran on the event loop"
            if cancel:
                task.cancel()
                await asyncio.sleep(0)  # Deliver cancellation while mkdir is still blocked.
                assert not task.done()
            release.set()
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    await task
                spawn.assert_not_called()
            else:
                assert await task == f"{scratch}\nsynthetic"
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
    assert scratch.stat().st_mode & 0o777 == 0o700


def test_workspace_home_identity_env_builds_shell_identity_fragment(tmp_path: Path) -> None:
    """The shared workspace HOME fragment should use stable workspace-relative XDG paths."""
    workspace = tmp_path / "workspace"

    assert workspace_home_identity_env(workspace) == {
        "HOME": str(workspace),
        "MINDROOM_AGENT_WORKSPACE": str(workspace),
        "XDG_CONFIG_HOME": str(workspace / ".config"),
        "XDG_DATA_HOME": str(workspace / ".local" / "share"),
        "XDG_STATE_HOME": str(workspace / ".local" / "state"),
    }


def test_workspace_home_contract_env_requires_full_identity_fragment(tmp_path: Path) -> None:
    """Shell subprocesses should forward the workspace contract only when identity is coherent."""
    workspace = tmp_path / "workspace"
    base_env = {
        **workspace_home_identity_env(workspace),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "PIP_CACHE_DIR": str(tmp_path / "cache" / "pip"),
        "UV_CACHE_DIR": str(tmp_path / "cache" / "uv"),
        "PYTHONPYCACHEPREFIX": str(tmp_path / "cache" / "pycache"),
        "VIRTUAL_ENV": str(tmp_path / "venv"),
    }

    assert _workspace_home_contract_env_from_process_env(base_env) == base_env

    mismatched_env = dict(base_env)
    mismatched_env["XDG_DATA_HOME"] = str(tmp_path / "other-data")
    assert _workspace_home_contract_env_from_process_env(mismatched_env) == {}


def test_shell_subprocess_env_exports_workspace_from_base_dir_without_home_contract(tmp_path: Path) -> None:
    """Local execution keeps the host HOME but still exports the workspace env var."""
    workspace = tmp_path / "workspace"

    env = shell_subprocess_env(
        {},
        call_environment=ToolEnvironment(),
        base_process_env={"HOME": "/home/host-user"},
        workspace_dir=workspace,
    )

    assert env["MINDROOM_AGENT_WORKSPACE"] == str(workspace.resolve())
    assert env["HOME"] == "/home/host-user"


def test_shell_subprocess_env_replaces_incomplete_workspace_contract(tmp_path: Path) -> None:
    """An unvalidated process workspace must not override the local agent workspace."""
    workspace = tmp_path / "workspace"
    stale_workspace = tmp_path / "stale-workspace"
    base_env = {
        "HOME": "/home/host-user",
        "MINDROOM_AGENT_WORKSPACE": str(stale_workspace),
    }

    env = shell_subprocess_env(
        {"MINDROOM_AGENT_WORKSPACE": str(stale_workspace)},
        call_environment=ToolEnvironment(),
        base_process_env=base_env,
        workspace_dir=workspace,
    )

    assert env["MINDROOM_AGENT_WORKSPACE"] == str(workspace.resolve())
    assert env["HOME"] == "/home/host-user"


def test_shell_subprocess_env_prefers_worker_home_contract_over_base_dir(tmp_path: Path) -> None:
    """The worker workspace HOME contract stays authoritative over the base_dir fallback."""
    contract_workspace = tmp_path / "contract-workspace"
    base_env = {
        **workspace_home_identity_env(contract_workspace),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
        "PIP_CACHE_DIR": str(tmp_path / "cache" / "pip"),
        "UV_CACHE_DIR": str(tmp_path / "cache" / "uv"),
        "PYTHONPYCACHEPREFIX": str(tmp_path / "cache" / "pycache"),
        "VIRTUAL_ENV": str(tmp_path / "venv"),
    }

    env = shell_subprocess_env(
        {},
        call_environment=ToolEnvironment(),
        base_process_env=base_env,
        workspace_dir=tmp_path / "other-base-dir",
    )

    assert env["MINDROOM_AGENT_WORKSPACE"] == str(contract_workspace)
    assert env["HOME"] == str(contract_workspace)


@pytest.mark.parametrize("sandbox", [False, True], ids=["ordinary-runner", "sandbox"])
def test_shell_strips_runner_state_from_sandboxed_call_overlays_only(sandbox: bool) -> None:
    """The final scrub covers per-call overlays without affecting other runner calls."""
    runner_key = "MINDROOM_SANDBOX_DEDICATED_WORKER_KEY"
    subprocess_env = shell_subprocess_env(
        {},
        call_environment=ToolEnvironment(values={runner_key: "worker-key", "NO_PROXY": "localhost"}),
        process_environ={},
        in_sandbox_request=True,
        sandbox=sandbox,
    )
    assert subprocess_env.get(runner_key) == (None if sandbox else "worker-key")
    assert subprocess_env["NO_PROXY"] == "localhost"


@pytest.mark.parametrize("sandbox", [False, True], ids=["ordinary-runner", "sandbox"])
@pytest.mark.parametrize("source", ["process", "base", "call"])
def test_shell_strips_python_environment_in_sandbox_only(sandbox: bool, source: str) -> None:
    """Neither inherited nor explicit Python settings should survive the sandbox's final scrub."""
    python_env = {"VIRTUAL_ENV": "/opt/venv", "PYTHONPATH": "/opt/python"}
    subprocess_env = shell_subprocess_env(
        {},
        call_environment=ToolEnvironment(values=python_env if source == "call" else {}),
        base_process_env=python_env if source == "base" else None,
        process_environ={"PATH": "/usr/bin", **(python_env if source == "process" else {})},
        in_sandbox_request=True,
        sandbox=sandbox,
    )
    assert subprocess_env["PATH"] == "/usr/bin"
    for name, value in python_env.items():
        assert subprocess_env.get(name) == (None if sandbox else value)


@pytest.mark.asyncio
async def test_local_shell_replaces_stale_agent_workspace_env(tmp_path: Path) -> None:
    """Local shell execution should replace a stale process workspace with base_dir."""
    workspace = tmp_path / "agent-workspace"
    workspace.mkdir()
    runtime_paths = _make_runtime_paths(
        tmp_path,
        process_env={
            "HOME": str(tmp_path / "host-home"),
            "MINDROOM_AGENT_WORKSPACE": str(tmp_path / "stale-workspace"),
        },
    )
    tool = get_tool_by_name(
        "shell",
        runtime_paths,
        runs_in_worker=False,
        worker_target=None,
        tool_init_overrides={"base_dir": str(workspace)},
        tools=builtin_tool_registry(),
    )
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint('printf %s "$MINDROOM_AGENT_WORKSPACE"')
    assert result == str(workspace.resolve())


def test_run_shell_command_description_uses_portable_workspace_paths(tmp_path: Path) -> None:
    """The shell description should give workspace guidance valid in every execution mode."""
    workspace = tmp_path / "workspace"
    runtime_paths = _make_runtime_paths(tmp_path, process_env={"HOME": "/home/host-user"})
    tool = get_tool_by_name(
        "shell",
        runtime_paths,
        runs_in_worker=False,
        worker_target=None,
        tool_init_overrides={"base_dir": str(workspace)},
        tools=builtin_tool_registry(),
    )

    description = _get_run_shell_command_function(tool).description
    assert description is not None
    assert "Always use relative paths" in description
    assert "$MINDROOM_AGENT_WORKSPACE" in description
    assert "worker-routed execution maps `~` to the workspace" in description
    assert "local execution maps it to the host home" in description
    assert description.count("Working method:") == 1
    assert "[cwd:" not in description
    assert "until <check>; do sleep 10; done" in description


def test_proxied_run_shell_command_description_does_not_claim_host_home(tmp_path: Path) -> None:
    """The model-facing proxy description must not misidentify worker execution as local."""
    workspace = tmp_path / "workspace"
    runtime_paths = _make_runtime_paths(
        tmp_path,
        process_env={
            "HOME": "/home/host-user",
            "MINDROOM_SANDBOX_EXECUTION_MODE": "all",
        },
    )
    tool = get_tool_by_name(
        "shell",
        runtime_paths,
        worker_target=None,
        tool_init_overrides={"base_dir": str(workspace)},
        tools=builtin_tool_registry(),
    )

    description = _get_run_shell_command_function(tool).description
    assert description is not None
    assert "worker-routed execution maps `~` to the workspace" in description
    assert "`~` and `$HOME` point at the host home" not in description


def test_run_shell_command_description_has_no_workspace_note_without_base_dir(tmp_path: Path) -> None:
    """Without a workspace there is no cwd contract to describe, but the working method still applies."""
    tool = _get_toolkit(tmp_path)

    description = _get_run_shell_command_function(tool).description
    assert description is not None
    assert "[cwd:" not in description
    assert description.count("Working method:") == 1


@pytest.mark.asyncio
async def test_local_shell_does_not_inherit_dotenv(tmp_path: Path) -> None:
    """Local commands keep CLI paths available without inheriting config-adjacent .env values."""
    (tmp_path / ".env").write_text("FIXTURE_DOTENV_ONLY=from-dotenv\n", encoding="utf-8")
    runtime_paths = resolve_runtime_paths(
        config_path=tmp_path / "config.yaml",
        storage_path=tmp_path / "storage",
        process_env={},
    )
    tool = get_tool_by_name(
        "shell",
        runtime_paths,
        runs_in_worker=False,
        worker_target=None,
        tools=builtin_tool_registry(),
    )

    result = await tool.functions["run_shell_command"](
        'printf "%s" "${FIXTURE_DOTENV_ONLY-unset}|$MINDROOM_CONFIG_PATH|$MINDROOM_STORAGE_PATH"',
    )
    assert result == f"unset|{runtime_paths.config_path}|{runtime_paths.storage_root}"


@pytest.mark.parametrize("explicit", [False, True], ids=["defaults", "overridden"])
@pytest.mark.asyncio
async def test_run_shell_command_non_interactive_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
) -> None:
    """Non-interactive defaults ignore ambient values but yield to configured exports and call changes."""
    monkeypatch.setenv("TERM", "ambient-term")
    monkeypatch.setenv("NO_COLOR", "ambient-color")
    paths = _make_runtime_paths(
        tmp_path,
        process_env={"TERM": "configured-term", "PAGER": "configured-pager", "GIT_PAGER": "configured-git-pager"},
    )
    tool = get_tool_by_name(
        "shell",
        paths,
        runs_in_worker=False,
        worker_target=None,
        tools=builtin_tool_registry(),
        tool_config_overrides={"extra_env_passthrough": "TERM,PAGER,GIT_PAGER"} if explicit else None,
    )
    overrides = {"NO_COLOR": None, "PAGER": None, "GIT_PAGER": "call-pager"} if explicit else {}
    with collected_tool_environment(ToolEnvironment(values=overrides)):
        result = await tool.functions["run_shell_command"](
            'printf "%s" "${NO_COLOR-unset}|${TERM-unset}|${PAGER-unset}|${GIT_PAGER-unset}"',
        )

    assert result == ("unset|configured-term|unset|call-pager" if explicit else "1|dumb|cat|cat")


@pytest.mark.parametrize("explicit", [False, True], ids=["ambient", "overridden"])
@pytest.mark.asyncio
async def test_local_shell_filters_only_ambient_authenticated_proxies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
) -> None:
    """An authenticated proxy needs explicit passthrough or a call override, unlike a credential-free proxy."""
    configured = "http://fixture:example@configured.invalid:8080"
    injected = "http://fixture:example@injected.invalid:8080"
    public = "http://public.invalid:8080"
    monkeypatch.setenv("HTTP_PROXY", "http://fixture:example@ambient.invalid:8080")
    paths = _make_runtime_paths(tmp_path, process_env={"HTTPS_PROXY": configured, "http_proxy": public})
    tool = get_tool_by_name(
        "shell",
        paths,
        runs_in_worker=False,
        worker_target=None,
        tools=builtin_tool_registry(),
        tool_config_overrides={"extra_env_passthrough": "HTTPS_PROXY"} if explicit else None,
    )
    with collected_tool_environment(ToolEnvironment(values={"HTTP_PROXY": injected} if explicit else {})):
        result = await tool.functions["run_shell_command"](
            'printf "%s" "${HTTP_PROXY-unset}|${HTTPS_PROXY-unset}|${http_proxy-unset}"',
        )

    assert result == (f"{injected}|{configured}|{public}" if explicit else f"unset|unset|{public}")


@pytest.mark.asyncio
async def test_login_bash_preserves_runtime_path_after_profile_reset(tmp_path: Path) -> None:
    """MindRoom shell calls should keep runtime PATH even when login startup rewrites it."""
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    fake_bash = fake_bin / "bash"
    fake_bash.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-lc" ]; then\n'
        "  export PATH=/profile/default\n"
        '  case "$2" in *worker-env*) exit 53 ;; esac\n'
        '  exec /bin/sh -c "$2"\n'
        "fi\n"
        'exec /bin/sh "$@"\n',
        encoding="utf-8",
    )
    fake_bash.chmod(0o755)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "models:\n  default:\n    provider: openai\n    id: gpt-6-astra\nagents: {}\nrouter:\n  model: default\n",
        encoding="utf-8",
    )
    runtime_paths = resolve_runtime_paths(
        config_path=config_path,
        storage_path=tmp_path / "storage",
        process_env={"PATH": "/worker-env/bin:/usr/bin:/bin"},
    )
    tool = get_tool_by_name(
        "shell",
        runtime_paths,
        runs_in_worker=False,
        worker_target=None,
        tools=builtin_tool_registry(),
    )
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint([str(fake_bash), "-lc", "printf '%s' \"$PATH\""])

    assert result == "/worker-env/bin:/usr/bin:/bin"


@pytest.mark.asyncio
async def test_run_shell_command_stops_a_command_past_its_timeout(tmp_path: Path) -> None:
    """A command past its timeout is stopped, and the call returns its output so far without a handle."""
    runtime_paths = _make_runtime_paths(tmp_path)
    tool = get_tool_by_name(
        "shell",
        runtime_paths,
        runs_in_worker=False,
        worker_target=None,
        tool_init_overrides={"base_dir": str(tmp_path)},
        tools=builtin_tool_registry(),
    )
    entrypoint = tool.functions["run_shell_command"]

    result = await entrypoint(["bash", "-c", "echo started; sleep 300"], kill_after=1)

    assert result == ToolOutcome(
        content="Stopped after 1s.\nOutput:\nstarted",
        is_error=True,
        counts_as_tool_failure=False,
    )


@pytest.mark.asyncio
async def test_only_a_job_command_runs_past_the_default_time_limit(tmp_path: Path) -> None:
    """Without a timeout, a call that runs as a background job has no limit and any other call has the default."""
    entrypoint = _get_run_shell_command_function(_get_toolkit(tmp_path)).entrypoint
    command = ["bash", "-c", "sleep 0.6; echo done"]

    with patch("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.2):
        stopped = await entrypoint(command)
        with job_control_context(JobControl()):
            finished = await entrypoint(command)

    assert stopped == ToolOutcome(content="Stopped after 0.2s.", is_error=True, counts_as_tool_failure=False)
    assert finished == "done"


@pytest.mark.asyncio
async def test_a_shell_call_reports_its_output_as_its_progress(tmp_path: Path) -> None:
    """A shell call's output tail reaches whoever owns the call, such as its job, while the command runs."""
    entrypoint = _get_run_shell_command_function(_get_toolkit(tmp_path)).entrypoint
    reports: list[str] = []

    with patch("mindroom.shell.output._PROGRESS_INTERVAL_SECONDS", 0.1), tool_progress_reporter(reports.append):
        result = await entrypoint(["bash", "-c", "echo building; sleep 0.5; echo built"])

    assert result == "building\nbuilt"
    assert reports[0] == "building"


@pytest.mark.asyncio
async def test_a_progress_meter_reports_only_its_latest_state(tmp_path: Path) -> None:
    """A line a command redraws with carriage returns, such as a download meter, reports only what it shows last."""
    entrypoint = _get_run_shell_command_function(_get_toolkit(tmp_path)).entrypoint
    reports: list[str] = []
    command = "printf 'fetching\\n10%%\\r50%%\\r100%%'; timeout 0.5 tail -f /dev/null; echo"

    with patch("mindroom.shell.output._PROGRESS_INTERVAL_SECONDS", 0.1), tool_progress_reporter(reports.append):
        await entrypoint(["bash", "-c", command])

    assert reports[0] == "fetching\n10%\r50%\r100%"
    assert shown_progress(reports[0]) == "fetching\n100%"


@pytest.mark.asyncio
async def test_a_running_commands_output_is_reported_whole(tmp_path: Path) -> None:
    """A private key longer than the shown output is reported from its first line, so the shown output masks it."""
    entrypoint = _get_run_shell_command_function(_get_toolkit(tmp_path)).entrypoint
    reports: list[str] = []
    key_lines = " ".join(f"'MIIE{index:02d}{'A' * 56}'" for index in range(25))
    command = (
        f"printf '%s\\n' provisioning '-----BEGIN PRIVATE KEY-----' {key_lines} '-----END PRIVATE KEY-----' waiting; "
        "timeout 0.5 tail -f /dev/null; echo done"
    )

    with patch("mindroom.shell.output._PROGRESS_INTERVAL_SECONDS", 0.1), tool_progress_reporter(reports.append):
        await entrypoint(["bash", "-c", command])

    assert reports[0].startswith("provisioning\n-----BEGIN PRIVATE KEY-----")
    assert reports[0].endswith("waiting")
    assert "A" * 56 not in shown_progress(reports[0])


@pytest.mark.parametrize("size", ["small", "combined-oversized", "newest-oversized"])
@pytest.mark.parametrize("stderr_last", [False, True], ids=["stdout-last", "stderr-last"])
def test_progress_keeps_whole_streams_within_the_redaction_budget(size: str, *, stderr_last: bool) -> None:
    """Neither stream is safe to show if its sibling or the combined report cannot be inspected."""
    budget = REDACTION_MAX_TEXT_INPUT_CHARS
    assert budget == _MAX_PROGRESS_REPORT_CHARS
    reports: list[str] = []
    stdout, stderr = (ShellOutputBuffer(max_bytes=budget * 2) for _ in range(2))
    out, err = "step 1/2", "warning: unused variable"
    opaque_value = "opaque-example-passphrase"
    if size == "combined-oversized":
        out, err = "progress\n" * 4_000 + opaque_value, "warning\n" * 4_300 + "Password:"
    elif size == "newest-oversized":
        prompt = "\nPassword:"
        if stderr_last:
            # The Stderr heading alone makes this too large.
            out, err = opaque_value, "x" * (budget - len(prompt)) + prompt
        else:
            out, err = "x" * budget + prompt, opaque_value
    writes = [(stdout, out), (stderr, err)]
    with patch("mindroom.shell.output._PROGRESS_INTERVAL_SECONDS", 0):
        progress = ShellOutputProgress(reports.append, stdout, stderr)
        for buffer, text in writes if stderr_last else reversed(writes):
            buffer.append(text)
        progress.poll()

    assert not stdout.capped
    assert not stderr.capped
    [report] = reports
    assert len(report) <= budget
    if size != "small":
        stdout_count = f"[stdout: {len(out)} bytes printed]"
        stderr_count = f"[stderr: {len(err)} bytes printed]"
        assert report == (f"{stdout_count}\n{stderr_count}" if stderr_last else f"{stderr_count}\n{stdout_count}")
        assert opaque_value not in shown_progress(report)
    else:
        assert report == (f"{out}\nStderr:\n{err}" if stderr_last else f"Stderr:\n{err}\nStdout:\n{out}")


@pytest.mark.parametrize("stderr_only", [False, True], ids=["stdout-only", "stderr-only"])
def test_newlines_alone_do_not_add_a_stream_to_progress(*, stderr_only: bool) -> None:
    """A blank stream by itself emits nothing and does not add a heading to its intact sibling."""
    stdout, stderr = ShellOutputBuffer(), ShellOutputBuffer()
    reports: list[str] = []
    with patch("mindroom.shell.output._PROGRESS_INTERVAL_SECONDS", 0):
        progress = ShellOutputProgress(reports.append, stdout, stderr)
        stdout.append("\n")
        stderr.append("\n")
        progress.poll()
        assert reports == []
        (stderr if stderr_only else stdout).append("ready\n")
        progress.poll()
    assert reports == ["Stderr:\n\nready" if stderr_only else "\nready"]


def test_a_quiet_commands_unchanged_output_is_not_read_again() -> None:
    """A command that prints nothing new, such as a dev server waiting for requests, costs its progress checks nothing."""
    reports: list[str] = []
    stdout, stderr = ShellOutputBuffer(), ShellOutputBuffer()
    stdout.append("listening on :8000\n")

    with (
        patch("mindroom.shell.output._PROGRESS_INTERVAL_SECONDS", 0),
        patch.object(ShellOutputBuffer, "text", autospec=True, side_effect=ShellOutputBuffer.text) as read,
    ):
        progress = ShellOutputProgress(reports.append, stdout, stderr)
        for _ in range(5):
            progress.poll()

    assert reports == ["listening on :8000"]
    assert read.call_count == 2


@pytest.mark.asyncio
async def test_a_command_never_reads_the_terminal_mindroom_runs_in(tmp_path: Path) -> None:
    """A command that reads stdin sees end of input instead of waiting on the primary's own stdin."""
    entrypoint = _get_run_shell_command_function(_get_toolkit(tmp_path)).entrypoint
    # A silent pipe stands in for the terminal a foreground `mindroom run` reads from.
    read_end, write_end = os.pipe()
    saved_stdin = os.dup(0)
    os.dup2(read_end, 0)
    try:
        result = await entrypoint("read -r line; echo read:$?", kill_after=5)
    finally:
        os.dup2(saved_stdin, 0)
        for fd in (saved_stdin, read_end, write_end):
            os.close(fd)

    assert result == "read:1"


@pytest.mark.asyncio
@pytest.mark.parametrize("seconds", [0, -5])
async def test_a_timeout_that_is_not_positive_is_rejected_before_the_command_runs(tmp_path: Path, seconds: int) -> None:
    """A zero or negative timeout would stop the command at once, so the call explains the argument instead."""
    entrypoint = _get_run_shell_command_function(_get_toolkit(tmp_path)).entrypoint
    marker = tmp_path / "ran"

    result = await entrypoint(["touch", str(marker)], kill_after=seconds)

    assert result == ToolOutcome(
        content="Error: kill_after must be a positive number of seconds; omit it for the default limit.",
        is_error=True,
    )
    assert not marker.exists()


def _parse_background_receipt(message: str) -> tuple[int, str]:
    pid_match = re.search(r"moved to the background \(PID (\d+)\)\.", message)
    log_match = re.search(r"^Log: (\S+) \(receives ongoing", message, flags=re.MULTILINE)
    assert pid_match is not None, message
    assert log_match is not None, message
    return int(pid_match.group(1)), log_match.group(1)


async def _wait_for_log_marker(log_path: Path, marker: str, *, max_wait_seconds: float = 3.0) -> str:
    deadline = time.monotonic() + max_wait_seconds
    while time.monotonic() < deadline:
        if log_path.exists() and marker in (text := log_path.read_text(encoding="utf-8")):
            return text
        await asyncio.sleep(0.02)
    return log_path.read_text(encoding="utf-8") if log_path.exists() else ""


def _workspace_shell_entrypoint(tmp_path: Path) -> tuple[Path, ToolFunction]:
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    tool = get_tool_by_name(
        "shell",
        _make_runtime_paths(tmp_path),
        runs_in_worker=False,
        worker_target=None,
        tool_init_overrides={"base_dir": str(workspace)},
        tools=builtin_tool_registry(),
    )
    return workspace, _get_run_shell_command_function(tool)


@pytest.mark.asyncio
async def test_scoped_auto_background_untimed_streams_log_and_exits_cleanly(tmp_path: Path) -> None:
    """The background receipt can wait and print the quoted log from a call in a different directory."""
    root = tmp_path / "agent's files"
    root.mkdir()
    workspace, fn = _workspace_shell_entrypoint(root)
    (workspace / "build").mkdir()
    cmd = "echo before-out; echo before-err >&2; sleep 0.5; echo after-out; echo after-err >&2"

    async with shell_background_scope() as scope:
        with patch("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.2):
            receipt = await fn.entrypoint(cmd, workdir="build")
        assert isinstance(receipt, str)
        assert scope.had_backgrounded is True
        pid, rel_log = _parse_background_receipt(receipt)
        assert receipt.startswith(f"Still running after 0.2s; moved to the background (PID {pid}).")
        assert rel_log.startswith(".mindroom/shell/")
        assert f"Stop: kill -- -{pid}" in receipt
        assert "It is stopped automatically when this turn ends." in receipt

        wait = next(line.removeprefix("Wait: ") for line in receipt.splitlines() if line.startswith("Wait: "))
        log_path = workspace.resolve() / rel_log
        assert wait.endswith(f"&& tail -n 200 -- {shlex.quote(str(log_path))}")
        log_text = await fn.entrypoint(wait, workdir="build", kill_after=5)
        assert isinstance(log_text, str)
        assert all(text in log_text for text in ("before-out", "before-err", "after-out", "after-err"))
        assert "[MindRoom: exited with code 0]" in log_text

    # Verify receipt preview formatting deterministically without relying on subprocess startup timing.
    stdout_buf = ShellOutputBuffer()
    stdout_buf.append("before-out\n")
    stderr_buf = ShellOutputBuffer()
    stderr_buf.append("before-err\n")
    preview = format_auto_background_message(
        pid=4242,
        timeout=0.2,
        log_path=workspace / ".mindroom" / "shell" / "4242-deadbeef.log",
        display_root=str(workspace),
        max_runtime_seconds=None,
        no_output_path=None,
        stdout_buf=stdout_buf,
        stderr_buf=stderr_buf,
        tail=10,
    )
    assert "Output:\nbefore-out" in preview
    assert "Stderr:\nbefore-err" in preview


@pytest.mark.asyncio
@pytest.mark.parametrize("read_only", ["permissions", "log-parent", "mount", "explicit"])
async def test_read_only_workspace_backgrounds_with_temp_log(
    tmp_path: Path,
    read_only: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A read-only log directory forces scratch logs, but only a read-only workspace prevents spilling."""
    workspace = tmp_path / "workspace"
    log_parent = workspace / ".mindroom" if read_only == "log-parent" else workspace
    log_parent.mkdir(parents=True)
    monkeypatch.setattr("mindroom.tools.shell.tempfile.gettempdir", lambda: str(tmp_path))
    paths = _make_runtime_paths(tmp_path, process_env={"MINDROOM_SANDBOX_RUNNER_MODE": "1"})
    with bind_shell_dispatch_context(
        socket_path="",
        process_environ=None,
        named_execution="read_only" if read_only == "explicit" else None,
    ):
        tool = shell_tools()(base_dir=workspace, runtime_paths=paths, in_sandbox_request=True)
    if read_only in {"permissions", "log-parent"}:
        if os.geteuid() == 0:
            pytest.skip("root ignores directory permissions")
        log_parent.chmod(0o555)
    if read_only == "mount":
        statvfs = os.statvfs
        monkeypatch.setattr(
            os,
            "statvfs",
            lambda path: SimpleNamespace(f_flag=os.ST_RDONLY) if path == workspace else statvfs(path),
        )

    try:
        with patch("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.2):
            async with shell_background_scope() as scope:
                receipt = await tool.functions["run_shell_command"]("echo before; sleep 0.5; echo after")
                assert scope.had_backgrounded
                assert isinstance(receipt, str)
                _, log = _parse_background_receipt(receipt)
                log_path = Path(log)
                assert log_path.parent == tmp_path / f"mindroom-shell-logs-{os.getuid()}"
                log_text = await _wait_for_log_marker(log_path, "[MindRoom: exited with code 0]")
                assert log_text == "before\nafter\n\n[MindRoom: exited with code 0]\n"
        assert list(workspace.rglob("*")) == ([log_parent] if read_only == "log-parent" else [])

        request = prepare_tool_output_file(ToolOutputFilePolicy(workspace), tool_name="run_shell_command")
        assert not isinstance(request, dict)
        output_size = _MAX_OUTPUT_BYTES + 1024
        token = _active_output_request.set(request)
        try:
            foreground = await tool.functions["run_shell_command"](
                [sys.executable, "-c", f"print('x' * {output_size})"],
            )
        finally:
            _active_output_request.reset(token)
        if read_only == "log-parent":
            assert isinstance(foreground, ToolOutputFileHandled)
            assert isinstance(foreground.result, dict)
            receipt = foreground.result["mindroom_tool_output"]
            assert receipt["status"] == "saved_to_file"
            saved = workspace / receipt["path"]
            assert saved.read_text(encoding="utf-8") == "x" * output_size + "\n"
            assert not list(log_parent.iterdir())
        else:
            assert isinstance(foreground, str)
            assert not list(workspace.iterdir())
    finally:
        log_parent.chmod(0o755)


@pytest.mark.asyncio
async def test_scoped_short_timeout_kills_inline_without_backgrounding(tmp_path: Path) -> None:
    """A scoped command with timeout <= wait limit is killed inline rather than backgrounded."""
    workspace, fn = _workspace_shell_entrypoint(tmp_path)

    with patch("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 2):
        async with shell_background_scope() as scope:
            result = await fn.entrypoint(["bash", "-c", "echo start; sleep 10"], kill_after=1)
            assert result == ToolOutcome(
                content="Stopped after 1s.\nOutput:\nstart",
                is_error=True,
                counts_as_tool_failure=False,
            )
            assert scope.had_backgrounded is False
            assert len(scope.registry._records) == 0
            assert not (workspace / ".mindroom" / "shell").exists()


@pytest.mark.asyncio
async def test_scoped_long_timeout_backgrounds_then_kills_at_deadline(tmp_path: Path) -> None:
    """A scoped command with timeout > wait backgrounds at wait, then stops at its total timeout."""
    workspace, fn = _workspace_shell_entrypoint(tmp_path)

    with patch("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.2):
        async with shell_background_scope():
            receipt = await fn.entrypoint(["bash", "-c", "sleep 10"], kill_after=1)
            assert isinstance(receipt, str)
            pid, rel_log = _parse_background_receipt(receipt)
            assert "It will be stopped after 1s total, or automatically when this turn ends." in receipt

            log_text = await _wait_for_log_marker(workspace / rel_log, "[MindRoom: stopped after 1s timeout")
            assert "[MindRoom: stopped after 1s timeout (exit code " in log_text
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)


@pytest.mark.asyncio
async def test_scope_exit_stops_running_process_group_and_writes_trailer(tmp_path: Path) -> None:
    """Closing a shell background scope stops its running process group and writes the turn-ended trailer."""
    workspace, fn = _workspace_shell_entrypoint(tmp_path)

    with patch("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.2):
        async with shell_background_scope():
            receipt = await fn.entrypoint(["bash", "-c", "sleep 10"])
            assert isinstance(receipt, str)
            pid, rel_log = _parse_background_receipt(receipt)
            os.kill(pid, 0)

    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    log_text = (workspace / rel_log).read_text(encoding="utf-8")
    assert "[MindRoom: stopped when turn ended]" in log_text


@pytest.mark.parametrize("max_bytes", [MAX_READ_BYTES // 2, 2 * MAX_READ_BYTES])
def test_only_implicit_shell_spills_are_limited_to_the_workspace_read_cap(tmp_path: Path, max_bytes: int) -> None:
    """Implicit spills stay readable; callers of explicit output redirects keep their configured cap."""
    policy = ToolOutputFilePolicy(workspace_root=tmp_path, max_bytes=max_bytes)
    for path in (None, "explicit.txt"):
        request = prepare_tool_output_file(policy, tool_name="run_shell_command", output_path=path)
        assert not isinstance(request, dict)
        token = _active_output_request.set(request)
        try:
            destination, spill = _shell_output_policies(allow_spill=True)
        finally:
            _active_output_request.reset(token)
        if path is None:
            assert destination is None
            assert spill is not None
            assert spill.max_bytes == min(max_bytes, MAX_READ_BYTES)
        else:
            assert spill is None
            assert destination is not None
            assert destination.max_bytes == max_bytes


@pytest.mark.asyncio
async def test_auto_background_with_output_path_returns_handled_and_leaves_target_untouched(tmp_path: Path) -> None:
    """Auto-backgrounding closes output capture without writing or overwriting mindroom_output_path."""
    workspace, fn = _workspace_shell_entrypoint(tmp_path)
    target = workspace / "existing.txt"
    target.write_text("keep-me", encoding="utf-8")
    policy = ToolOutputFilePolicy(workspace_root=workspace, max_bytes=1024 * 1024)
    request = prepare_tool_output_file(policy, tool_name="run_shell_command", output_path="existing.txt")
    assert not isinstance(request, dict)

    with patch("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.2):
        async with shell_background_scope():
            token = _active_output_request.set(request)
            try:
                direct = await fn.entrypoint(["bash", "-c", "echo hi; sleep 5"])
            finally:
                _active_output_request.reset(token)
            assert isinstance(direct, ToolOutputFileHandled)
            assert isinstance(direct.result, str)
            assert "No output file was saved to existing.txt because the command is still running." in direct.result
            assert target.read_text(encoding="utf-8") == "keep-me"

            wrapped = with_output_files(fn, policy)
            wrapped_result = await wrapped.entrypoint(["bash", "-c", "sleep 5"], mindroom_output_path="existing.txt")
            assert isinstance(wrapped_result, str)
            assert "No output file was saved to existing.txt because the command is still running." in wrapped_result
            assert target.read_text(encoding="utf-8") == "keep-me"


@pytest.mark.asyncio
async def test_background_log_size_cap_writes_truncation_notice_and_exit_trailer(tmp_path: Path) -> None:
    """A background log caps body bytes with one notice while still appending the exit trailer."""
    log_dir = tmp_path / "logs"
    registry = ProcessRegistry()
    cmd = 'python3 -c \'import time; print("A" * 80, flush=True); time.sleep(0.35); print("B" * 200, flush=True)\''
    try:
        result = await registry.run_or_background(
            namespace="cap-test",
            argv=["bash", "-c", cmd],
            env=dict(os.environ),
            cwd=str(tmp_path),
            tail=10,
            timeout=0.15,
            background_log=BackgroundLogPolicy(log_dir=str(log_dir), max_bytes=120),
        )
        assert result.handle is not None
        log_path = Path(registry._records[result.handle]._log_path or "")
        log_text = await _wait_for_log_marker(log_path, "[MindRoom: exited with code 0]")
        assert "[Log truncated at 120 bytes limit; command output continues without being logged.]" in log_text
        assert log_text.count("[Log truncated") == 1
        assert "[MindRoom: exited with code 0]" in log_text
    finally:
        await registry.close_namespace("cap-test")


@pytest.mark.asyncio
@pytest.mark.parametrize("overflow", [False, True])
async def test_background_log_exact_limit_does_not_truncate_until_overflow(tmp_path: Path, overflow: bool) -> None:
    """Writing exactly max_bytes does not emit a truncation notice until extra bytes actually overflow."""
    policy = BackgroundLogPolicy(log_dir=str(tmp_path / "exact-limit"), max_bytes=10)
    log = BackgroundLogWriter(
        policy,
        pid=100,
        handle="11111111",
        active_paths=set(),
        stdout_buf=ShellOutputBuffer(),
        stderr_buf=ShellOutputBuffer(),
    )
    log.write("0123456789")
    if overflow:
        log.write("X")
    log.finish("\n[MindRoom: exited with code 0]\n")
    notice = "\n[Log truncated at 10 bytes limit; command output continues without being logged.]\n" if overflow else ""
    assert log.path.read_text(encoding="utf-8") == f"0123456789{notice}\n[MindRoom: exited with code 0]\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("symlink_target", [".mindroom", ".mindroom/shell"])
async def test_background_log_rejects_symlink_directories(tmp_path: Path, symlink_target: str) -> None:
    """Auto-backgrounding refuses symlinked .mindroom or .mindroom/shell and kills the command."""
    workspace, fn = _workspace_shell_entrypoint(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    link = workspace / symlink_target
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(outside)

    with patch("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.2):
        async with shell_background_scope() as scope:
            result = await fn.entrypoint(["bash", "-c", "sleep 10"])
            assert isinstance(result, ToolOutcome)
            assert result.is_error
            assert result.content.startswith("Error: Failed to open background shell log:")
            assert len(scope.registry._records) == 0
            assert list(outside.iterdir()) == []


def test_background_rejection_enforces_per_namespace_and_total_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    """ProcessRegistry._background_rejection enforces closed registry, per-namespace cap, total cap, and duplicates."""
    record = BackgroundProcess(
        namespace="ns-a",
        handle="shell:11111111",
        pid=1234,
        managed=ManagedProcess(SimpleNamespace(pid=1234, returncode=None)),  # type: ignore[arg-type]
    )
    registry = ProcessRegistry()
    registry._records[record.handle] = record
    registry.closed = True
    assert registry._background_rejection(namespace="ns-a", handle="shell:22222222") == (
        "Error: Shell turn already ended."
    )
    registry.closed = False
    monkeypatch.setattr("mindroom.shell.registry.MAX_BACKGROUNDED", 1)
    assert registry._background_rejection(namespace="ns-a", handle="shell:22222222") == (
        "Error: Too many backgrounded processes (1/1). Kill or wait for existing ones before running more."
    )
    assert registry._background_rejection(namespace="ns-b", handle="shell:22222222") is None
    monkeypatch.setattr("mindroom.shell.registry._MAX_TOTAL_BACKGROUNDED", 1)
    assert registry._background_rejection(namespace="ns-b", handle="shell:22222222") == (
        "Error: Too many backgrounded processes (1/1). Kill or wait for existing ones before running more."
    )
    monkeypatch.setattr("mindroom.shell.registry.MAX_BACKGROUNDED", 4)
    monkeypatch.setattr("mindroom.shell.registry._MAX_TOTAL_BACKGROUNDED", 4)
    assert registry._background_rejection(namespace="ns-a", handle=record.handle) == (
        f"Error: Shell handle '{record.handle}' is already registered."
    )


def test_shell_request_budget_caps_auto_background_wait() -> None:
    """auto_background=True caps foreground request budget at the default wait plus grace."""
    assert shell_request_budget_seconds("shell", "run_shell_command", {"kill_after": 600}) == 630.0
    assert (
        shell_request_budget_seconds("shell", "run_shell_command", {"kill_after": 600}, auto_background=True) == 150.0
    )
    assert shell_request_budget_seconds("shell", "run_shell_command", {"kill_after": 30}, auto_background=True) == 60.0
    assert shell_request_budget_seconds("shell", "run_shell_command", {}, auto_background=True) == 150.0


def test_background_log_dir_ownership_checks_leaf_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A foreign-owned .mindroom parent is allowed when the leaf log directory is owned by the current user."""
    from mindroom.shell import background_log as background_log_module  # noqa: PLC0415

    mounted_ws = tmp_path / "mounted"
    parent_mindroom = mounted_ws / ".mindroom"
    leaf_shell = parent_mindroom / "shell"
    leaf_shell.mkdir(parents=True)
    parent_ino = parent_mindroom.stat().st_ino
    real_fstat = os.fstat

    def fake_fstat(fd: int) -> object:
        st = real_fstat(fd)
        return SimpleNamespace(st_uid=os.geteuid() + 1) if st.st_ino == parent_ino else st

    monkeypatch.setattr(os, "fstat", fake_fstat)
    with background_log_module._open_log_dir(leaf_shell):
        pass
    monkeypatch.undo()

    owned_dir = tmp_path / "foreign"
    owned_dir.mkdir()
    monkeypatch.setattr(os, "geteuid", lambda: owned_dir.stat().st_uid + 1)
    with (
        pytest.raises(PermissionError, match="not owned by the current user"),
        background_log_module._open_log_dir(owned_dir),
    ):
        pass


@pytest.mark.asyncio
async def test_background_log_sweep_filters_generated_names_and_kill_all_trailer(tmp_path: Path) -> None:
    """Sweep only touches generated <pid>-<hex>.log names, protects recent logs, and kill_all writes a trailer."""
    from mindroom.shell import background_log as background_log_module  # noqa: PLC0415

    log_dir = tmp_path / "sweep"
    log_dir.mkdir()
    now = time.time()
    expired = log_dir / "1001-deadbeef.log"
    expired.write_text("old", encoding="utf-8")
    os.utime(expired, (now - 25 * 3600, now - 25 * 3600))
    old_evict = log_dir / "1002-cafebabe.log"
    old_evict.write_text("evict", encoding="utf-8")
    os.utime(old_evict, (now - 600, now - 600))
    unrelated = log_dir / "build.log"
    unrelated.write_text("keep", encoding="utf-8")
    os.utime(unrelated, (now - 25 * 3600, now - 25 * 3600))
    recent_files = []
    for idx in range(66):
        recent = log_dir / f"{2000 + idx}-{idx:08x}.log"
        recent.write_text("live", encoding="utf-8")
        recent_files.append(recent)
    with background_log_module._open_log_dir(log_dir) as dir_fd:
        sweep_generated_output(
            dir_fd,
            name_pattern=background_log_module._BACKGROUND_LOG_NAME_RE,
            active_names=set(),
        )
    assert not expired.exists()
    assert not old_evict.exists()
    assert unrelated.exists()
    assert all(path.exists() for path in recent_files)

    # ProcessRegistry.kill_all writes a stop trailer to active auto-backgrounded logs.
    registry = ProcessRegistry()
    policy = BackgroundLogPolicy(log_dir=str(tmp_path / "kill-all-logs"))
    result = await registry.run_or_background(
        namespace="shutdown-test",
        argv=["bash", "-c", "echo hi; sleep 30"],
        env=dict(os.environ),
        cwd=str(tmp_path),
        tail=10,
        timeout=0.15,
        background_log=policy,
    )
    assert result.handle is not None
    log_path = Path(registry._records[result.handle]._log_path or "")
    registry.kill_all()
    assert "[MindRoom: stopped]" in log_path.read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_auto_backgrounded_natural_exit_preserves_detached_nohup_child(tmp_path: Path) -> None:
    """An auto-backgrounded command that exits naturally leaves detached nohup children alive."""
    workspace, fn = _workspace_shell_entrypoint(tmp_path)
    detached_pid_file = workspace / "detached.pid"
    cmd = f"sleep 0.35; nohup sleep 30 >/dev/null 2>&1 & echo $! > {detached_pid_file}; exit 0"
    detached_pid: int | None = None
    try:
        with patch("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.15):
            async with shell_background_scope() as scope:
                result = await fn.entrypoint(["bash", "-c", cmd])
                assert isinstance(result, str)
                assert "Still running after 0.15s" in result
                assert len(scope.registry._records) == 1
                record = next(iter(scope.registry._records.values()))
                assert record.monitor_task is not None
                await asyncio.wait_for(record.monitor_task, timeout=5.0)
                assert record.finished
                assert record.return_code == 0
                detached_pid = int(detached_pid_file.read_text(encoding="utf-8").strip())
                os.kill(detached_pid, 0)
                log_text = Path(record._log_path or "").read_text(encoding="utf-8")
                assert "[MindRoom: exited with code 0]" in log_text
        # Still alive after the scope closes cleanly because the parent command already exited naturally.
        os.kill(detached_pid, 0)
    finally:
        if detached_pid is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(detached_pid, signal.SIGKILL)


@pytest.mark.asyncio
async def test_sigterm_to_backgrounded_leader_still_kills_sigterm_ignoring_child(tmp_path: Path) -> None:
    """Stopping a backgrounded leader via kill -- -PID still SIGKILLs children that ignore SIGTERM."""
    workspace, fn = _workspace_shell_entrypoint(tmp_path)
    child_pid_file = workspace / "child.pid"
    child_script = (
        "import os, pathlib, signal, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "tmp = pathlib.Path(sys.argv[1] + '.tmp'); "
        "tmp.write_text(str(os.getpid()), encoding='utf-8'); "
        "os.replace(tmp, sys.argv[1]); "
        "time.sleep(30)"
    )
    parent_script = (
        "import subprocess, sys, time; "
        "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]]); "
        "time.sleep(30)"
    )
    child_pid: int | None = None
    try:
        with patch("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.2):
            async with shell_background_scope() as scope:
                result = await fn.entrypoint([sys.executable, "-c", parent_script, child_script, str(child_pid_file)])
                assert isinstance(result, str)
                assert "Still running after 0.2s" in result
                record = next(iter(scope.registry._records.values()))
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if child_pid_file.exists():
                        break
                    await asyncio.sleep(0.02)
                assert child_pid_file.exists()
                child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
                os.kill(child_pid, 0)
                # Simulate model running `kill -- -PID` (SIGTERM to process group).
                os.killpg(record.pid, signal.SIGTERM)
                assert record.monitor_task is not None
                await asyncio.wait_for(record.monitor_task, timeout=5.0)
                assert record.return_code == -signal.SIGTERM
                if sys.platform == "linux":
                    await assert_linux_pid_not_running(child_pid)
                else:
                    kill_deadline = time.monotonic() + 2.0
                    while time.monotonic() < kill_deadline:
                        try:
                            os.kill(child_pid, 0)
                        except ProcessLookupError:
                            break
                        await asyncio.sleep(0.02)
                    else:
                        pytest.fail(f"SIGTERM-ignoring child {child_pid} stayed alive after leader SIGTERM")
    finally:
        if child_pid is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(child_pid, signal.SIGKILL)


@pytest.mark.parametrize(
    ("chunks", "max_bytes", "max_lines", "expected_lines"),
    [
        (("1\n2", "\n3"), 100, 2, ["2", "3"]),
        (("1\n2", "\n3\n"), 100, 2, ["2", "3"]),
        (("1\n2\n", "3\n4\n"), 100, 2, ["3", "4"]),
        (("a", "b\n", "c", "d\n", "e"), 100, 2, ["cd", "e"]),
        (("1\n2\n3\n4\n5\n",), 8, 2, ["4", "5"]),
        (("1\n2\n3\n4\n", "5\n6\n7\n8"), 10, 3, ["6", "7", "8"]),
        (("1\n", "\U0001f389"), 2, 1, []),
        (("\U0001f389ab", "cd"), 6, 5, ["abcd"]),
        (("aaaaaaaaaa\n", "b\n"), 10, 5, ["aaaaaaa", "b"]),
    ],
)
def test_output_buffer_matches_naive_reference_trimming(
    chunks: tuple[str, ...],
    max_bytes: int,
    max_lines: int,
    expected_lines: list[str],
) -> None:
    """Incremental line/byte trimming matches naive whole-buffer trimming across chunk boundaries."""
    buf = ShellOutputBuffer(max_lines=max_lines, max_bytes=max_bytes)
    ref_text, ref_bytes_capped, ref_lines_capped = "", False, False
    for raw in chunks:
        buf.append(raw)
        ref_text += raw
        encoded = ref_text.encode("utf-8", errors="replace")
        if len(encoded) > max_bytes:
            ref_text = encoded[-max_bytes:].decode("utf-8", errors="ignore")
            ref_bytes_capped = True
        split = ref_text.split("\n")
        keep = max_lines + ref_text.endswith("\n")
        if len(split) > keep:
            ref_text = "\n".join(split[-keep:])
            ref_lines_capped = True
        ref_bytes = len(ref_text.encode("utf-8", errors="replace"))
        ref_lines = ref_text.removesuffix("\n").split("\n") if ref_text else []
        assert (buf.text(), buf.lines(), len(buf)) == (ref_text, ref_lines, len(ref_lines))
        assert (buf.byte_count, buf.retained_newlines) == (ref_bytes, ref_text.count("\n"))
        assert (buf.bytes_capped, buf.lines_capped) == (ref_bytes_capped, ref_lines_capped)
    assert buf.lines() == expected_lines


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param("API key: \rAPI_KEY: example-only-value", REDACTED, id="redrawn-api-key-label"),
        pytest.param(
            "fetching\n-----BEGIN PRIVATE KEY-----\rredrawn\nsecret body\n-----END PRIVATE KEY-----\nready",
            REDACTED,
            id="pem-opener-before-redraw",
        ),
    ],
)
def test_display_masks_credentials_across_shell_redraws(raw: str, expected: str) -> None:
    """The shell passes the original frames to the display redactor so it can mask both kinds of redraw."""
    stdout, stderr = ShellOutputBuffer(), ShellOutputBuffer()
    stdout.append(raw)
    reports: list[str] = []
    with patch("mindroom.shell.output._PROGRESS_INTERVAL_SECONDS", 0):
        ShellOutputProgress(reports.append, stdout, stderr).poll()
    assert reports == [raw]
    assert shown_progress(reports[0]) == expected


@pytest.mark.parametrize("rotate_by", ["bytes", "lines"])
def test_progress_withholds_whole_retained_lines_after_rotation(rotate_by: str) -> None:
    """Even when no partial first line survives, a multiline credential opener may have rotated out."""
    opener = "-----BEGIN PRIVATE KEY-----\n" if rotate_by == "bytes" else "password:\n"
    body = "sensitive body\nmore secret\n"
    limits = {"max_bytes": len(body)} if rotate_by == "bytes" else {"max_lines": 2}
    stdout, stderr = ShellOutputBuffer(**limits), ShellOutputBuffer()
    stdout.append(opener + body)
    sibling = "opaque-example-passphrase\n"
    stderr.append(sibling)
    assert stdout.capped
    assert not stdout.partial_head
    assert stdout.text() == body

    reports: list[str] = []
    with patch("mindroom.shell.output._PROGRESS_INTERVAL_SECONDS", 0):
        progress = ShellOutputProgress(reports.append, stdout, stderr)
        progress.poll()
        stdout.append(body)
        progress.poll()

    printed = len(opener + body)
    stderr_count = f"[stderr: {len(sibling)} bytes printed]"
    assert reports == [
        f"[stdout: {printed} bytes printed]\n{stderr_count}",
        f"{stderr_count}\n[stdout: {printed + len(body)} bytes printed]",
    ]


@pytest.mark.asyncio
async def test_output_buffer_and_run_command_preserve_tail_after_64kib_chunk_and_followup() -> None:
    """A tiny write after a full 50 KiB retained chunk slices the head bytes instead of evicting the whole chunk."""
    block = "".join(f"{i:04d}:" + "x" * 58 + "\n" for i in range(1024))
    expected_tail = [*(f"{i:04d}:" + "x" * 58 for i in range(925, 1024)), "done"]
    buf = ShellOutputBuffer()
    buf.append(block)
    buf.append("done\n")
    buf_lines = buf.render(tail=100).splitlines()
    assert buf_lines[0].startswith("[Showing the last 100 of 1025 lines; output truncated to the last 51200 bytes.")
    assert buf_lines[1:] == expected_tail

    script = (
        "import sys, time\n"
        "sys.stdout.write(''.join(f'{i:04d}:' + 'x' * 58 + '\\n' for i in range(1024)))\n"
        "sys.stdout.flush()\n"
        "time.sleep(0.05)\n"
        "sys.stdout.write('done\\n')\n"
    )
    result = await run_foreground(
        argv=[sys.executable, "-c", script],
        env=dict(os.environ),
        cwd=None,
        tail=100,
        timeout=5.0,
    )
    cmd_lines = result.message.splitlines()
    assert cmd_lines[0].startswith("[Showing the last 100 of 1025 lines; output truncated to the last 51200 bytes.")
    assert cmd_lines[1:] == expected_tail


@pytest.mark.asyncio
async def test_read_stream_paces_only_capped_bursts_without_active_capture(tmp_path: Path) -> None:
    """Capped reads pace once per burst when capture is absent/errored; transport pauses around sleep."""
    pace_calls = 0

    async def fake_pace(_stream: asyncio.StreamReader) -> None:
        nonlocal pace_calls
        pace_calls += 1

    def make_stream(payload: bytes) -> asyncio.StreamReader:
        reader = asyncio.StreamReader()
        reader.feed_data(payload)
        reader.feed_eof()
        return reader

    sub_burst = b"x" * (8 * (_CAPPED_STREAM_BURST_READS + 1))
    one_burst = b"x" * (8 * (_CAPPED_STREAM_BURST_READS + 2))
    with (
        patch("mindroom.shell.output._STREAM_READ_CHUNK_BYTES", 8),
        patch("mindroom.shell.output._pace_capped_stream", side_effect=fake_pace),
    ):
        await drain_text_stream(make_stream(b"12345678"), ShellOutputBuffer(max_bytes=16))
        await drain_text_stream(make_stream(sub_burst), ShellOutputBuffer(max_bytes=8))
        active = SpoolStream(max_bytes=1024, directory=str(tmp_path))
        await drain_text_stream(make_stream(one_burst), ShellOutputBuffer(max_bytes=8), active)
        active.file.close()
        assert pace_calls == 0

        buffer = ShellOutputBuffer(max_bytes=8)
        policy = ShellSpillPolicy(str(tmp_path), 1024, auto_save_threshold_bytes=512)
        with contextlib.closing(ShellOutputSpill(policy, buffer, ShellOutputBuffer())) as spill:
            await drain_text_stream(make_stream(one_burst), buffer, extra_sinks=[spill.append])
            assert pace_calls == 1
            assert await spill.publish("") is not None

        overflow = SpoolStream(max_bytes=10, directory=str(tmp_path))
        await drain_text_stream(make_stream(one_burst), ShellOutputBuffer(max_bytes=8), overflow)
        overflow.file.close()
        assert overflow.error is not None
        assert pace_calls == 2

    pace_calls = 0
    bulk_under_free = b"x" * (65536 * (_CAPPED_STREAM_BURST_READS + 2))
    bulk_two_bursts_past_free = b"x" * (65536 * (3 + 2 * _CAPPED_STREAM_BURST_READS + 1))
    with patch("mindroom.shell.output._pace_capped_stream", side_effect=fake_pace):
        await drain_text_stream(make_stream(bulk_under_free), ShellOutputBuffer())
        assert pace_calls == 0
        with patch("mindroom.shell.output._CAPPED_STREAM_BULK_FREE_BYTES", 256 * 1024):
            await drain_text_stream(make_stream(bulk_two_bursts_past_free), ShellOutputBuffer())
        assert pace_calls == 2

    events: list[str] = []

    class _FakeTransport(asyncio.ReadTransport):
        def is_closing(self) -> bool:
            return False

        def pause_reading(self) -> None:
            events.append("pause")

        def resume_reading(self) -> None:
            events.append("resume")

    async def fake_sleep(_delay: float) -> None:
        events.append("sleep")

    with patch("mindroom.shell.output.asyncio.sleep", side_effect=fake_sleep):
        reader = asyncio.StreamReader()
        reader.set_transport(_FakeTransport())
        await _pace_capped_stream(reader)
        assert events == ["pause", "sleep", "resume"]
        events.clear()
        await _pace_capped_stream(asyncio.StreamReader())
        assert events == ["sleep"]


@pytest.mark.asyncio
async def test_spinning_stdout_writer_does_not_starve_event_loop_cpu() -> None:
    """A continuously flushing subprocess stays well below event-loop CPU saturation and stops cleanly."""
    script = "import sys; w=sys.stdout.write; f=sys.stdout.flush\nwhile True: w('>>> \\n'); f()"
    t0, c0 = time.perf_counter(), time.process_time()
    result = await run_foreground(
        argv=[sys.executable, "-u", "-c", script],
        env=dict(os.environ),
        cwd=None,
        tail=10,
        timeout=1.5,
        on_progress=lambda _text: None,
    )
    cpu, wall = time.process_time() - c0, time.perf_counter() - t0
    assert result.message.startswith("Stopped after 1.5s.")
    assert ">>> " in result.message
    assert cpu / wall < 0.30, f"Expected low event-loop CPU ratio, got {cpu:.3f}s / {wall:.3f}s"


@pytest.mark.asyncio
async def test_fast_exiting_large_output_command_keeps_final_lines(tmp_path: Path) -> None:
    """A fast-exiting command writing over 50 KiB finishes cleanly without truncating its final lines."""
    entrypoint = _get_run_shell_command_function(_get_toolkit(tmp_path)).entrypoint
    result = await entrypoint(
        [sys.executable, "-c", "for i in range(2000): print(f'line-{i:04d}:' + 'x' * 40)"],
        tail=5,
    )
    assert "of 2000 lines; output truncated to the last 51200 bytes." in result
    assert result.endswith("line-1998:" + "x" * 40 + "\nline-1999:" + "x" * 40)


@pytest.mark.asyncio
async def test_finite_bulk_writer_finishes_quickly_with_intact_tail() -> None:
    """An 8 MiB burst of 1 KiB lines plus a 100-line tail finishes quickly with all 100 tail lines intact."""
    script = (
        "import sys\n"
        "w = sys.stdout.write\n"
        "line = 'x' * 1023 + '\\n'\n"
        "for _ in range(8192): w(line)\n"
        "for i in range(99): w(f'tail-{i:03d}\\n')\n"
        "w('done\\n')\n"
    )
    t0 = time.perf_counter()
    result = await run_foreground(
        argv=[sys.executable, "-c", script],
        env=dict(os.environ),
        cwd=None,
        tail=100,
        timeout=5.0,
    )
    wall = time.perf_counter() - t0
    lines = result.message.splitlines()
    assert wall < 3.0, f"Expected 8 MiB bulk writer to finish well under 3s, took {wall:.2f}s"
    assert lines[0].startswith("[Showing the last 100 of 8292 lines; output truncated to the last 51200 bytes.")
    assert lines[1:] == [*(f"tail-{i:03d}" for i in range(99)), "done"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("real_shell_refusal")
async def test_execute_tool_call_shell_outcome_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """execute_tool_call propagates shell is_error/counts_as_tool_failure across signals, refusals, stderr, and bg."""
    paths = _make_runtime_paths(tmp_path, process_env={"MINDROOM_SANDBOX_RUNNER_MODE": "true"})
    tools = builtin_tool_registry()
    fn = _get_run_shell_command_function(
        get_tool_by_name("shell", paths, runs_in_worker=False, worker_target=None, tools=tools),
    )
    with bind_shell_dispatch_context(socket_path="", process_environ=None, named_execution="named"):
        named_fn = _get_run_shell_command_function(
            get_tool_by_name("shell", paths, runs_in_worker=False, worker_target=None, tools=tools),
        )
    refused_fn = _get_run_shell_command_function(_shell_for_config(tmp_path, {"allow_shell_without_worker": False}))
    ctx = ToolCallContext(run_id="r", session_id="s", user_id="@a:t", call_id="c")

    for target, args, flags, prefix in (
        (fn, {"args": "kill -KILL $$"}, (True, False), "Exit code -9"),
        (named_fn, {"args": ["/definitely-missing-xyz"]}, (True, False), "Exit code 127\nStderr:\n"),
        (fn, {"args": "echo hi", "kill_after": 0}, (True, True), "Error: kill_after"),
        (refused_fn, {"args": "echo hi"}, (True, True), "Error: Shell commands run only in a worker"),
        (fn, {"args": "echo ok; echo warn >&2"}, (False, True), "ok\nStderr:\nwarn"),
    ):
        out = await execute_tool_call(target, args, ctx, middleware=())
        assert (out.is_error, out.counts_as_tool_failure) == flags
        assert out.content.startswith(prefix)

    monkeypatch.setattr("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.15)
    async with shell_background_scope() as scope:
        bg = await execute_tool_call(fn, {"args": "echo bg; sleep 30"}, ctx, middleware=())
        assert (bg.is_error, scope.had_backgrounded) == (False, True)

    monkeypatch.setattr("mindroom.shell.registry.MAX_BACKGROUNDED", 0)
    async with shell_background_scope():
        rejected = await named_fn.entrypoint(["bash", "-c", "sleep 30"])
    assert isinstance(rejected, ToolOutcome)
    assert (rejected.is_error, rejected.counts_as_tool_failure) == (True, True)
    assert rejected.content.startswith("Error: Too many backgrounded")


@pytest.mark.skipif(sys.platform != "linux", reason="Linux session scan is Linux-only")
@pytest.mark.asyncio
async def test_scope_exit_stops_new_pgid_sigterm_ignoring_child_and_preserves_nohup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turn-end scope close kills a SIGTERM-ignoring `timeout` child in a new PGID while preserving `nohup`."""
    if shutil.which("timeout") is None:
        pytest.skip("requires GNU timeout")
    monkeypatch.delenv("MINDROOM_SHELL_SYSTEMD_SLICE", raising=False)
    workspace, fn = _workspace_shell_entrypoint(tmp_path)
    info_file = workspace / "timeout-child.info"
    nohup_file = workspace / "nohup.pid"
    child_script = (
        "import os, pathlib, signal, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "tmp = pathlib.Path(sys.argv[1] + '.tmp'); "
        "tmp.write_text(f'{os.getpid()} {os.getpgid(0)} {os.getsid(0)}', encoding='utf-8'); "
        "os.replace(tmp, sys.argv[1]); time.sleep(30)"
    )
    py_cmd = f"{shlex.quote(sys.executable)} -c {shlex.quote(child_script)} {shlex.quote(str(info_file))}"
    child_pgid: int | None = None
    nohup_pid: int | None = None
    try:
        with patch("mindroom.shell.policy._DEFAULT_RUN_TIMEOUT_SECONDS", 0.2):
            async with shell_background_scope():
                await fn.entrypoint(
                    [
                        "bash",
                        "-c",
                        f"nohup sleep 30 >/dev/null 2>&1 & echo $! > {shlex.quote(str(nohup_file))}; exit 0",
                    ],
                )
                nohup_pid = int(nohup_file.read_text(encoding="utf-8").strip())
                os.kill(nohup_pid, 0)

                receipt = await fn.entrypoint(["bash", "-c", f"timeout 60 {py_cmd}; true"])
                assert isinstance(receipt, str)
                leader_pid, rel_log = _parse_background_receipt(receipt)
                for _ in range(150):
                    if info_file.exists():
                        break
                    await asyncio.sleep(0.02)
                assert info_file.exists()
                child_pid, child_pgid, child_sid = (int(tok) for tok in info_file.read_text(encoding="utf-8").split())
                assert child_pgid != leader_pid
                assert child_sid == leader_pid
                os.kill(child_pid, 0)

        await assert_linux_pid_not_running(child_pid)
        assert "[MindRoom: stopped when turn ended]" in (workspace / rel_log).read_text(encoding="utf-8")
        # Cleanly exited `nohup` child still survives turn-end scope close.
        os.kill(nohup_pid, 0)
    finally:
        if child_pgid is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(child_pgid, signal.SIGKILL)
        if nohup_pid is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.kill(nohup_pid, signal.SIGKILL)
