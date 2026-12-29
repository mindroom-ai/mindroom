"""The one tool a directory-sandboxed subagent can call."""

from __future__ import annotations

from dataclasses import replace
from subprocess import DEVNULL
from typing import TYPE_CHECKING

from mindroom.delegation.workers import local_child_launch_settings
from mindroom.egress_broker.service import execution_env_for_local_child
from mindroom.shell.local_sandbox import LocalSandboxError
from mindroom.shell.policy import normalize_shell_args
from mindroom.shell.runner import run_foreground
from mindroom.tool_system.authoring import Toolkit, tool
from mindroom.tool_system.tool_function import ToolOutcome

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget
    from mindroom.workers.models import WorkerSandboxConfig

__all__ = ["LocalSubagentShell"]


class LocalSubagentShell(Toolkit):
    """Run only bounded foreground commands; no inherited tool middleware or environment."""

    def __init__(
        self,
        paths: RuntimePaths,
        sandbox: WorkerSandboxConfig,
        authorize_launch: Callable[[], tuple[Path, ResolvedWorkerTarget] | None],
    ) -> None:
        self._paths, self._sandbox, self._authorize_launch = paths, sandbox, authorize_launch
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
            launch = self._authorize_launch()
            if launch is None:
                return ToolOutcome(content="Local directory sandbox shell access was revoked.", is_error=True)
            caller_root, worker_target = launch
            policy, env = local_child_launch_settings(self._paths, self._sandbox, caller_root)
            if self._sandbox.network:
                policy = replace(policy, broker_env=execution_env_for_local_child(worker_target))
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
