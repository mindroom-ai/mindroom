"""Run plugin tool hooks around a subagent job."""

from __future__ import annotations

import time
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mindroom.tool_system.tool_hooks import dispatch_external_tool_hooks

if TYPE_CHECKING:
    from typing import Any

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.worker_routing import ToolExecutionIdentity

__all__ = ["DelegationHookState", "after_delegation", "before_delegation"]


@dataclass(frozen=True)
class DelegationHookState:
    """Inputs shared by a subagent job's before and after hooks."""

    execution_identity: ToolExecutionIdentity
    arguments: dict[str, Any]
    started_at: float
    tool_name: str
    blocked_result: str | None


async def before_delegation(
    *,
    execution_identity: ToolExecutionIdentity,
    arguments: dict[str, Any],
    tool_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
) -> DelegationHookState:
    """Run the plugin gate before child execution and retain its isolated inputs."""
    arguments = deepcopy(arguments)
    started_at = time.time()
    blocked_result = await dispatch_external_tool_hooks(
        execution_identity=execution_identity,
        config=config,
        runtime_paths=runtime_paths,
        tool_name=tool_name,
        arguments=arguments,
        before=True,
    )
    return DelegationHookState(execution_identity, arguments, started_at, tool_name, blocked_result)


async def after_delegation(
    state: DelegationHookState,
    *,
    config: Config,
    runtime_paths: RuntimePaths,
    result: str | None,
    error: BaseException | None = None,
) -> None:
    """Emit the final tool result when the job ends."""
    await dispatch_external_tool_hooks(
        execution_identity=state.execution_identity,
        config=config,
        runtime_paths=runtime_paths,
        tool_name=state.tool_name,
        arguments=state.arguments,
        before=False,
        result=state.blocked_result or result,
        error=error,
        blocked=state.blocked_result is not None,
        duration_ms=max(0, (time.time() - state.started_at) * 1000),
    )
