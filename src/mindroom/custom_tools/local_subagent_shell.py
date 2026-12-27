"""The one tool a directory-sandboxed subagent can call."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from subprocess import DEVNULL
from typing import TYPE_CHECKING

from mindroom.egress_broker.service import execution_env_for_local_child
from mindroom.shell.local_sandbox import LocalSandboxError, LocalSandboxPolicy, local_sandbox_launch_settings
from mindroom.shell.policy import normalize_shell_args
from mindroom.shell.runner import run_foreground
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.tool_function import ToolOutcome

if TYPE_CHECKING:
    from collections.abc import Callable

    from mindroom.constants import RuntimePaths
    from mindroom.runtime_resolution import ResolvedAgentRuntime
    from mindroom.workers.models import WorkerSandboxConfig

__all__ = ["LocalSubagentShell", "local_child_launch_settings"]


def local_child_launch_settings(
    paths: RuntimePaths,
    sandbox: WorkerSandboxConfig,
    root: Path,
) -> tuple[LocalSandboxPolicy, dict[str, str]]:
    """Validate the mount and build only its dedicated shell policy."""
    return local_sandbox_launch_settings(
        paths,
        mode="read_only" if sandbox.mount_read_only else "workspace_write",
        network="broker_only" if sandbox.network else "off",
        workspace=Path(sandbox.mount_dir or ""),
        directory_sandbox=root,
    )


class LocalSubagentShell(Toolkit):
    """Run only bounded foreground commands; no inherited tool middleware or environment."""

    def __init__(
        self,
        paths: RuntimePaths,
        sandbox: WorkerSandboxConfig,
        runtime: ResolvedAgentRuntime,
        eligible: Callable[[], bool],
    ) -> None:
        self._paths, self._sandbox, self._runtime, self._eligible = paths, sandbox, runtime, eligible
        super().__init__(name="shell", tools=[self.run_shell_command])

    allow_output_files = False

    @tool(offer_background_after=False, offer_output_path=False)
    async def run_shell_command(self, args: str | list[str], kill_after: int = 120) -> str | ToolOutcome:
        """Run a shell command in the mounted project.

        Args:
            args: Bash command string or argv list.
            kill_after: Timeout in seconds (1-120).

        """
        if not 1 <= kill_after <= 120:
            return ToolOutcome(content="kill_after must be between 1 and 120 seconds.", is_error=True)
        try:
            if not self._eligible():
                return ToolOutcome(content="Local directory sandbox shell access was revoked.", is_error=True)
            root = self._runtime.workspace.root.resolve()
            policy, env = local_child_launch_settings(self._paths, self._sandbox, root)
            if self._sandbox.network:
                broker_env, endpoint = execution_env_for_local_child(self._runtime.execution.worker_target)
                policy = replace(policy, broker_env=broker_env, broker_listener=endpoint)
            argv = normalize_shell_args(args)
            result = await run_foreground(
                argv=argv,
                env=env,
                cwd=None,
                sandbox=policy,
                stdin=DEVNULL,
                timeout=kill_after,
            )
        except (LocalSandboxError, OSError, ValueError) as exc:
            return ToolOutcome(content=f"Error: {exc}", is_error=True)
        return ToolOutcome(content=result.message, is_error=True) if result.failed else result.message
