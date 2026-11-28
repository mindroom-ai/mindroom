"""Build-time shell window bindings for the standard agent CLI."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from mindroom.agent_cli.lifetime import current_cli_lifetime
from mindroom.agent_cli.shell_access import reachable_shell_toolkits
from mindroom.agent_cli.shell_contract import CODE_EXECUTION_FUNCTION, SHELL_FUNCTION
from mindroom.tool_system.agent_tool_calls import cli_dispatch_active
from mindroom.tool_system.tool_function import CONFIRMATION_GATES

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["STANDARD_CLI_NOTE", "standard_cli_eligible", "wrap_native_shell_window"]

STANDARD_CLI_NOTE = (
    "Inside shell commands, `mindroom-agent` calls your other tools by name, so one script can combine many calls; "
    "run `mindroom-agent --help` for usage."
)


def standard_cli_eligible(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    execution_identity: ToolExecutionIdentity | None,
) -> bool:
    """Return whether a standard agent can call the CLI from an execution tool in a Matrix conversation."""
    return (
        execution_identity is not None
        and execution_identity.channel == "matrix"
        and bool(reachable_shell_toolkits(config, runtime_paths, agent_name))
    )


def _window_toolkit(function: ToolFunction) -> str | None:
    key = function.registered_toolkit, function.name
    # A shell job asks for approval before the command begins; a paused provider call resumes without this grant.
    if key == ("shell", SHELL_FUNCTION) and function.gate not in CONFIRMATION_GATES:
        return "shell"
    if key == ("code_execution", CODE_EXECUTION_FUNCTION) and function.gate is None:
        return "code_execution"
    return None


def wrap_native_shell_window(
    toolkits: Sequence[AdaptedToolkit],
    *,
    reachable: frozenset[str],
) -> tuple[tuple[AdaptedToolkit, ...], frozenset[str]]:
    """Bind each reachable, ungated execution function, returning the toolkits actually windowed."""
    windowed = set()
    adapted = []
    for toolkit in toolkits:
        functions = []
        for function in toolkit.functions:
            name = _window_toolkit(function)
            if name is not None and name in reachable:
                windowed.add(name)
                functions.append(
                    replace(function, entrypoint=_windowed(function.entrypoint, inline=name == "code_execution")),
                )
            else:
                functions.append(function)
        adapted.append(replace(toolkit, functions=tuple(functions)))
    return tuple(adapted), frozenset(windowed)


def _windowed(original: Callable[..., Any], *, inline: bool) -> Callable[..., Any]:
    @functools.wraps(original)
    async def windowed(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        lifetime = current_cli_lifetime()
        owner = lifetime.owner if lifetime is not None else None
        # Nested CLI shell calls already run inside their parent's window.
        if owner is not None and not cli_dispatch_active():
            shell_env = owner.code_execution_env if inline else owner.shell_env
            if shell_env is not None:
                return await owner.run_native_shell(
                    functools.partial(original, *args, **kwargs),
                    cancel_on_exit=inline,
                    shell_env=shell_env,
                )
        return await original(*args, **kwargs)

    return windowed
