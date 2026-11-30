"""One provider facade; canonical shell policy and execution belong to the turn owner."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.tool_system.invocation import current_tool_call
from mindroom.tool_system.tool_access import ToolKey
from mindroom.tool_system.tool_function import AdaptedToolkit, ToolValue  # The schema reads it from module globals.
from mindroom.tool_system.tool_schema import closed_parameters
from mindroom.tool_system.toolkits import adapt_callable

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


__all__ = ["minimal_bash_toolkit"]


def _bash_description(*, sandboxed: bool = False) -> str:
    cli_clause = "" if sandboxed else " No new `mindroom-agent` CLI calls after handoff."
    return (
        "Run Bash and return its output. Waits up to 120s; if still running with `timeout` omitted or >120s, "
        "backgrounds with a PID, live log path, and wait/stop commands. The command stops at `timeout` (if set) "
        f"or turn end.{cli_clause} Omit `timeout` (null) for builds, tests, or remote commands; only set "
        "`timeout` to hard-kill a command that may hang. For work that must outlive the turn, use "
        "`nohup cmd > out.log 2>&1 &`. Wait inside one command, not via repeated `sleep` calls."
    )


def minimal_bash_toolkit(
    execute: Callable[[ToolKey, dict[str, object], str], Awaitable[str | ToolValue]] | None = None,
    *,
    sandboxed: bool = False,
) -> AdaptedToolkit:
    """Project the agent's shell function into one provider-visible Bash function.

    The required execution owner retains the canonical prepared call, approval
    state, hooks, and dispatch-window lifetimes. There is intentionally no
    raw-worker or ordinary-proxy fallback here.
    """

    async def bash(
        command: str,
        timeout: int | None = None,  # noqa: ASYNC109
        tail: int | None = None,
        workdir: str | None = None,
    ) -> str | ToolValue:
        """Run a Bash command and return its output.

        Args:
            command: The Bash command to run.
            timeout: Hard-kill the command and its process group after this many seconds.
            tail: Omit (null) to let large output auto-spill to writable storage with a preview.
                Set only for the last N lines of each stream.
            workdir: Existing directory for this call (absolute or relative to the default command directory).

        """
        if not command.strip():
            msg = "Bash requires a command"
            raise ValueError(msg)
        arguments: dict[str, object] = {"args": command}
        if tail is not None:
            arguments["tail"] = tail
        if timeout is not None:
            arguments["timeout"] = timeout
        if workdir is not None:
            arguments["workdir"] = workdir
        call = current_tool_call()
        call_id = call.context.call_id if call is not None else None
        if execute is None or not call_id:
            msg = "Bash requires an active response owner"
            raise RuntimeError(msg)
        return await execute(ToolKey("shell", SHELL_FUNCTION), arguments, call_id)

    function = adapt_callable(bash)
    function = replace(
        function,
        description=_bash_description(sandboxed=sandboxed),
        parameters=closed_parameters(bash, function.parameters),
    )
    return AdaptedToolkit(name="minimal_bash", functions=(function,), instructions=None)
