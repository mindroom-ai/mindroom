"""Opt-in foreground Python execution in the agent's workspace."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from mindroom.agent_cli.shell_contract import CODE_EXECUTION_FUNCTION
from mindroom.tool_system.declarations import (
    SetupType,
    ToolCategory,
    ToolExecutionTarget,
    ToolFileAccess,
    ToolManagedInitArg,
)
from mindroom.tool_system.output_files import ToolOutputFileHandled
from mindroom.tool_system.registration import register_tool_with_metadata
from mindroom.tool_system.tool_function import ToolOutcome
from mindroom.tools.shell import (
    SHELL_BASE_DIR_FIELD,
    SHELL_ENV_AGENT_OVERRIDE_FIELDS,
    SHELL_ENV_CONFIG_FIELDS,
    ShellExecutionToolkit,
    _not_started,
)
from mindroom.workers.models import ScriptResourceProfileName  # noqa: TC001 - the tool schema reads it at runtime.

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.tool_function import ToolFunction


_PTC_RUNNER = str(Path(__file__).resolve().parents[1] / "agent_cli" / "ptc_runner.py")


class _CodeExecutionTools(ShellExecutionToolkit):
    """Run short foreground snippets in the shell execution environment."""

    offer_background_after = False

    def __init__(
        self,
        base_dir: Path | str | None = None,
        extra_env_passthrough: str | None = None,
        shell_path_prepend: str | None = None,
        *,
        runtime_paths: RuntimePaths,
        tool_output_workspace_root: Path | None = None,
        allow_without_worker: bool = False,
        named_workers: bool = False,
        in_sandbox_request: bool = False,
    ) -> None:
        super().__init__(
            base_dir,
            extra_env_passthrough,
            shell_path_prepend,
            name="code_execution_tools",
            tools=[self.run_code],
            runtime_paths=runtime_paths,
            tool_output_workspace_root=tool_output_workspace_root,
            allow_without_worker=allow_without_worker,
            named_workers=named_workers,
            in_sandbox_request=in_sandbox_request,
        )

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Only offer named-worker and sandbox selectors where worker routing supports them."""
        return self._execution_function(
            function,
            named_workers_note=(
                "Set worker to name a worker and resource_profile to size it on first use. "
                "Set sandbox=true for scratch isolation, or mount_dir (optionally mount_read_only=true) "
                "to expose only a workspace subdirectory. Isolated workers have no tool bridge or secrets."
            ),
        )

    async def run_code(
        self,
        code: str,
        timeout: int | None = None,  # noqa: ASYNC109
        tail: int = 200,
        workdir: str | None = None,
        worker: str | None = None,
        resource_profile: ScriptResourceProfileName | None = None,
        sandbox: bool | None = None,
        mount_dir: str | None = None,
        mount_read_only: bool | None = None,
    ) -> ToolOutcome | str | ToolOutputFileHandled:
        """Run Python in the workspace in the foreground (60s default, 120s max). Prints the final expression.

        Use print() for captured stdout, returned after the snippet exits.
        Call enabled tools with tool(toolkit, fn, **kwargs) or shell(cmd); use foreach(items, fn) or
        parallel(fns) for concurrent calls. Find tools with list_tools(), search_tools(q), and
        describe_tool(tk, fn). Helpers are pre-bound, or import them from mindroom.workflow.
        They cannot call tools in sandbox mode. Use workflow for durable/background work or
        agent(), spawn(), and ask_user().
        """
        refusal = self._refusal(
            named_worker=(
                worker is not None
                or resource_profile is not None
                or sandbox is True
                or mount_dir is not None
                or mount_read_only is True
            ),
        )
        if refusal is not None:
            return _not_started(refusal)
        if not code.strip() or "\0" in code or len(code.encode()) > 64 * 1024:
            return _not_started(
                "Code must be non-blank UTF-8 without NUL bytes and at most 64 KiB. For longer code, write a file and use shell or workflow.",
            )
        timeout = 60 if timeout is None else timeout
        if not 0 < timeout <= 120:
            return _not_started("timeout must be between 1 and 120 seconds; use shell or workflow for longer work.")
        if tail <= 0:
            return _not_started("tail must be positive.")
        subprocess_env = self._command_env(self._process_environ)
        # -P omits the current directory, but not a PYTHONPATH entry pointing there.
        subprocess_env.pop("PYTHONPATH", None)
        try:
            cwd = self._resolve_workdir(workdir, subprocess_env)
        except ValueError as exc:
            return _not_started(f"Error: {exc}")
        destination, spill = self._output_policies(mount_read_only)
        result = await self._command_runner(bg_scope=None, timeout=None, log_root=None)(
            argv=[sys.executable, "-u", "-P", _PTC_RUNNER, "--code", code],
            env=subprocess_env,
            cwd=cwd,
            tail=tail,
            timeout=timeout,
            output_destination=destination,
            spill_policy=spill,
            kill_group_after_exit=True,
        )
        value = (
            ToolOutcome(content=result.message, is_error=True, counts_as_tool_failure=result.execution_error)
            if result.failed
            else result.message
        )
        return ToolOutputFileHandled(value) if result.output_file_handled else value


@register_tool_with_metadata(
    name="code_execution",
    display_name="Code Execution",
    description="Run short Python snippets and combine MindRoom tools in code",
    category=ToolCategory.DEVELOPMENT,
    setup_type=SetupType.NONE,
    file_access=ToolFileAccess.UNCONFINED,
    executes_code=True,
    default_execution_target=ToolExecutionTarget.WORKER,
    consumes_workspace_paths=True,
    function_names=(CODE_EXECUTION_FUNCTION,),
    config_fields=[SHELL_BASE_DIR_FIELD, *SHELL_ENV_CONFIG_FIELDS],
    agent_override_fields=list(SHELL_ENV_AGENT_OVERRIDE_FIELDS),
    docs_url="https://docs.mindroom.chat/tools/execution-and-coding/#code_execution",
    managed_init_args=(
        ToolManagedInitArg.RUNTIME_PATHS,
        ToolManagedInitArg.TOOL_OUTPUT_WORKSPACE_ROOT,
        ToolManagedInitArg.IN_SANDBOX_REQUEST,
    ),
)
def code_execution_tools() -> type[_CodeExecutionTools]:
    """Return the inline Python execution toolkit."""
    return _CodeExecutionTools
