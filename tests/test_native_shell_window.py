"""A standard agent's native shell command runs inside its CLI window only when the shell tool offers it ungated."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING
from uuid import uuid4

import pytest

from mindroom.agent_cli.cli_shell_window import wrap_native_shell_window
from mindroom.agent_cli.lifetime import response_cli_lifetime
from mindroom.agent_cli.protocol import ToolCallOperation
from mindroom.agent_cli.session import CliTurnOwner, TurnToolRegistry
from mindroom.agent_cli.shell_contract import AgentCliShellEnv, current_agent_cli_shell_env
from mindroom.session_storage.agent_storage import create_agent_state_storage
from mindroom.tool_system.output_files import ToolOutputFilePolicy
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction, ToolGate
from tests.conftest import SETTLE_TIMEOUT_SECONDS, live_turn_tools_for_test
from tests.minimal_agent_fixtures import cli_window, settled_receipt
from tests.test_agent_tool_calls import _catalog, _toolkit

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from mindroom.agent_cli.turn import LiveTurnTools
    from mindroom.tool_system.tool_access import ToolKey

# The commands here never dial the CLI routes; they call the owner directly.
_SHELL_ENV = AgentCliShellEnv("http://127.0.0.1:9", "test-grant")


async def _run_shell_command(command: str) -> str:
    return f"ran {command}"


def _function(
    name: str,
    toolkit: str,
    *,
    authored: str | None = None,
    gate: ToolGate | None = None,
) -> ToolFunction:
    """Return a function of the registered tool ``toolkit``, which ``authored`` brings in when given."""
    return ToolFunction(
        name=name,
        toolkit=authored or toolkit,
        registered_toolkit=toolkit,
        description=None,
        parameters={"type": "object", "properties": {}, "required": []},
        gate=gate,
        entrypoint=_run_shell_command,
    )


def _toolkits(
    *,
    gate: ToolGate | None = None,
    shell_owner: str = "shell",
    authored: str | None = None,
) -> tuple[AdaptedToolkit, ...]:
    shell = _function("run_shell_command", shell_owner, authored=authored, gate=gate)
    return (
        AdaptedToolkit(name="calculator", functions=(_function("add", "calculator"),), instructions=None),
        AdaptedToolkit(name="shell", functions=(shell,), instructions=None),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("authored", [None, "openclaw_compat"], ids=["shell", "preset-shell"])
async def test_only_the_shell_command_is_windowed_and_runs_as_before_without_a_cli(authored: str | None) -> None:
    """The offered shell command gets the window wrapper, which calls the command directly outside a CLI.

    The shell tool's command is windowed whether the agent lists `shell` or a preset brings it in.
    """
    toolkits = _toolkits(authored=authored)

    windowed, wrapped = wrap_native_shell_window(toolkits, reachable=frozenset({"shell"}))

    assert wrapped == {"shell"}
    assert windowed[0] == toolkits[0]
    [shell] = windowed[1].functions
    assert shell.entrypoint is not _run_shell_command
    assert shell == replace(toolkits[1].functions[0], entrypoint=shell.entrypoint)
    assert await shell.entrypoint(command="ls") == "ran ls"


def test_a_confirmed_or_foreign_shell_command_stays_unwindowed() -> None:
    """An approved command resumes without this response's CLI, and only the shell tool's own command is windowed.

    A command that asks for its approval as its job never pauses the run, so it keeps its window.
    """
    reachable = frozenset({"shell"})
    for toolkits in (
        _toolkits(gate=ToolGate.POLICY),
        _toolkits(gate=ToolGate.CONFIRM),
        _toolkits(shell_owner="plugin"),
        _toolkits()[:1],
    ):
        assert wrap_native_shell_window(toolkits, reachable=reachable) == (toolkits, frozenset())
    assert wrap_native_shell_window(_toolkits(gate=ToolGate.JOB), reachable=reachable)[1] == {"shell"}


async def _allow(_key: ToolKey, _arguments: dict[str, object]) -> None:
    return None


async def _windowed_shell(
    tmp_path: Path,
    run: Callable[..., Awaitable[str]],
    *,
    toolkit: str = "shell",
) -> tuple[ToolFunction, LiveTurnTools]:
    """Return the windowed command and a response CLI owner whose catalog offers that command."""
    windowed, wrapped = wrap_native_shell_window((_toolkit(toolkit, run),), reachable=frozenset({toolkit}))
    assert wrapped == {toolkit}
    catalog = await _catalog(tmp_path, windowed)
    catalog.store = create_agent_state_storage("helper", tmp_path)
    owner = live_turn_tools_for_test(
        CliTurnOwner(catalog.runtime_context.execution_identity, "turn", "run"),
        catalog=catalog,
        authorize=_allow,
        output_file_policy=ToolOutputFilePolicy(tmp_path / "workspace"),
    )
    if toolkit == "shell":
        owner.shell_env = _SHELL_ENV
    else:
        owner.code_execution_env = _SHELL_ENV
    [shell] = windowed[0].functions
    return shell, owner


@pytest.mark.asyncio
async def test_with_the_response_cli_bound_the_shell_command_runs_in_its_own_window(tmp_path: Path) -> None:
    """The command runs in a window of its own, with the response's CLI environment exported to it."""
    seen: list[AgentCliShellEnv | None] = []

    async def run_shell_command(args: str) -> str:
        seen.append(current_agent_cli_shell_env())
        return f"ran {args}"

    shell, owner = await _windowed_shell(tmp_path, run_shell_command)
    async with response_cli_lifetime() as lifetime:
        lifetime.register(owner, TurnToolRegistry())
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            assert await shell.entrypoint(args="ls") == "ran ls"

    [env] = seen
    assert env is not None
    assert env.window is not None
    assert env.window.startswith("native-")
    assert env == replace(_SHELL_ENV, window=env.window)
    assert current_agent_cli_shell_env() is None


@pytest.mark.asyncio
async def test_inline_python_opens_its_own_window(tmp_path: Path) -> None:
    """Code execution needs no shell toolkit and exports its own grant and window."""

    async def run_code() -> str:
        cli_env = current_agent_cli_shell_env()
        assert cli_env is not None
        assert cli_env.window in owner._windows
        assert cli_env == replace(_SHELL_ENV, window=cli_env.window)
        return "python ran"

    function, owner = await _windowed_shell(tmp_path, run_code, toolkit="code_execution")
    async with response_cli_lifetime() as lifetime:
        lifetime.register(owner, None)
        assert await function.entrypoint() == "python ran"
        assert not owner._windows
    assert current_agent_cli_shell_env() is None


@pytest.mark.asyncio
async def test_a_shell_command_the_cli_dispatches_keeps_its_parent_command_s_window(tmp_path: Path) -> None:
    """A shell command called through the CLI from inside a windowed command opens no window of its own."""
    windows: dict[str, str | None] = {}

    async def run_shell_command(args: str) -> str:
        windows[args] = cli_window()
        if args == "outer":
            queued = await owner.operation(
                window=cli_window(),
                operation=ToolCallOperation(
                    operation="tools.call",
                    call_id=uuid4(),
                    toolkit="shell",
                    function="run_shell_command",
                    arguments={"args": "nested"},
                ),
            )
            receipt = await settled_receipt(owner, str(queued["call_id"]))
            assert receipt["status"] == "completed", receipt
        return f"ran {args}"

    shell, owner = await _windowed_shell(tmp_path, run_shell_command)
    async with response_cli_lifetime() as lifetime:
        lifetime.register(owner, TurnToolRegistry())
        async with asyncio.timeout(SETTLE_TIMEOUT_SECONDS):
            assert await shell.entrypoint(args="outer") == "ran outer"

    assert windows["outer"] is not None
    assert windows["outer"].startswith("native-")
    assert windows["nested"] == windows["outer"]
