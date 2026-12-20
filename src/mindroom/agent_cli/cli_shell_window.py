"""Shell window bindings and tool eligibility for the standard agent CLI."""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from mindroom.agent_cli.context import PYTHON_CLI_NOTE
from mindroom.agent_cli.lifetime import current_cli_lifetime
from mindroom.agent_cli.shell_access import minimal_shell_problems
from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.nested_callability import inline_nested_callable
from mindroom.tool_system.agent_tool_calls import cli_dispatch_active
from mindroom.tool_system.tool_function import CONFIRMATION_GATES

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.tool_function import AdaptedToolkit, ToolFunction
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, ToolExecutionIdentity

__all__ = ["STANDARD_CLI_NOTE", "cli_callable", "standard_cli_eligible", "wrap_native_shell_window"]

STANDARD_CLI_NOTE = f"Inside shell commands, use `mindroom-agent` to call other tools. {PYTHON_CLI_NOTE}"


def cli_callable(function: ToolFunction) -> bool:
    """Offer only calls that finish inside the shell command, without a gate, run control, or child agent.

    Approval-gated functions were removed already where approvals cannot pause. The job controls stay with the reply:
    a job read through the CLI is never saved as the reply's own call, so it would be reported again. A subagent call
    runs its child as the reply's own call or job, never inside a shell command. Native-only tools need run dispatch.
    """
    return inline_nested_callable(function)


def standard_cli_eligible(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    execution_identity: ToolExecutionIdentity | None,
    *,
    worker_target: ResolvedWorkerTarget,
) -> bool:
    """Return whether this standard agent's shell can reach MindRoom's CLI routes in a Matrix conversation."""
    return (
        execution_identity is not None
        and execution_identity.channel == "matrix"
        and not minimal_shell_problems(config, runtime_paths, agent_name, worker_target=worker_target)
    )


def wrap_native_shell_window(toolkits: Sequence[AdaptedToolkit]) -> tuple[AdaptedToolkit, ...] | None:
    """Return ``toolkits`` with the native `run_shell_command` running inside its own CLI window; None without one.

    ``toolkits`` are a run's, which offer each function name once; only the shell tool's own command is windowed,
    whether the agent lists `shell` or a preset brings it in.
    """
    ordinary = next(
        (
            function
            for toolkit in toolkits
            if toolkit.model_visible
            for function in toolkit.functions
            if function.name == SHELL_FUNCTION
        ),
        None,
    )
    if ordinary is None or ordinary.registered_toolkit != "shell" or ordinary.gate in CONFIRMATION_GATES:
        return None
    return tuple(
        replace(
            toolkit,
            functions=tuple(
                replace(function, entrypoint=_windowed(function.entrypoint))
                if function.gate not in CONFIRMATION_GATES
                and (function.registered_toolkit, function.name)
                in {("shell", SHELL_FUNCTION), ("shell", "run_worker_command")}
                else function
                for function in toolkit.functions
            ),
        )
        if any(function.registered_toolkit == "shell" for function in toolkit.functions)
        else toolkit
        for toolkit in toolkits
    )


def _windowed(original: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(original)
    async def windowed(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        lifetime = current_cli_lifetime()
        owner = lifetime.owner if lifetime is not None else None
        # Nested CLI shell calls already run inside their parent's window.
        if owner is None or owner.shell_env is None or cli_dispatch_active():
            return await original(*args, **kwargs)
        return await owner.run_native_shell(functools.partial(original, *args, **kwargs))

    return windowed
