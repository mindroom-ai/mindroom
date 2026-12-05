"""Minimal-mode eligibility shared by `!mode` and minimal subagents.

Every check reports a problem phrased as its fix, so an operator sees the
complete list at once instead of one requirement per attempt.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from mindroom.agent_cli.session import headless_agent_cli_endpoint
from mindroom.agent_cli.shell_access import minimal_shell_problems
from mindroom.agent_cli.shell_contract import SHELL_FUNCTION
from mindroom.approval.tool_approval import tool_may_require_approval
from mindroom.runtime_resolution import resolve_agent_execution
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.metadata import get_tool_by_name
from mindroom.tool_system.runtime_context import live_plugins
from mindroom.tool_system.toolkits import toolkit_function_names

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mindroom.config.main import Config
    from mindroom.config.models import EffectiveToolConfig
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.registry import ToolRegistry
    from mindroom.tool_system.worker_routing import ResolvedWorkerTarget, ToolExecutionIdentity

__all__ = ["minimal_mode_problems", "minimal_subagent_candidates", "render_minimal_mode_problems"]

_SETUP_URL = "https://docs.mindroom.chat/tools/agent-cli/#deployment-requirements"


def _effective_shell(config: Config, agent_name: str, tools: ToolRegistry) -> EffectiveToolConfig | None:
    """Return the agent's shell entry, whether it lists `shell` itself or a preset or another tool brings it in."""
    return next(
        (entry for entry in resolve_agent_tools(config, agent_name, tools).candidates() if entry.name == "shell"),
        None,
    )


def _shell_problems(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    worker_target: ResolvedWorkerTarget,
    *,
    tools: ToolRegistry | None = None,
) -> list[str]:
    """Check the agent's effective shell functions without opening integrations or a worker."""
    try:
        tools = tools if tools is not None else live_plugins(config, runtime_paths).tools
        shell = _effective_shell(config, agent_name, tools)
        if shell is None:
            return [f"Add the `shell` tool to `{agent_name}`, because minimal mode reaches every tool through it."]
        toolkit = get_tool_by_name(
            "shell",
            runtime_paths,
            tools=tools,
            runtime_config=config,
            tool_config_overrides=shell.tool_config_overrides,
            worker_target=worker_target,
            allowed_shared_services=(
                config.get_worker_grantable_credentials() if worker_target.worker_scope is not None else None
            ),
            runs_in_worker=False,
        )
    except (ImportError, ValueError):
        return [f"Fix the `shell` tool configuration of `{agent_name}` so it loads."]
    if SHELL_FUNCTION not in toolkit_function_names(toolkit):
        return [f"Allow the `{SHELL_FUNCTION}` shell function for `{agent_name}`."]
    return []


def minimal_mode_problems(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_name: str,
    execution_identity: ToolExecutionIdentity,
    *,
    require_api_server: bool = True,
    tools: ToolRegistry | None = None,
) -> list[str]:
    """Return every unmet agent and deployment requirement for one agent scope."""
    try:
        worker_target = resolve_agent_execution(
            agent_name,
            config,
            runtime_paths,
            execution_identity=execution_identity,
        ).worker_target
    except ValueError as exc:
        if execution_identity.channel != "headless":
            raise
        return [str(exc)]
    endpoint = headless_agent_cli_endpoint(execution_identity)
    problems = [
        *_shell_problems(config, runtime_paths, agent_name, worker_target, tools=tools),
        *minimal_shell_problems(
            config,
            runtime_paths,
            agent_name,
            worker_target=worker_target,
            require_api_server=require_api_server,
            headless_base_url=endpoint.base_url if endpoint is not None else None,
            tools=tools,
        ),
    ]
    if execution_identity.channel == "headless" and tool_may_require_approval(
        config,
        SHELL_FUNCTION,
        agent_name=agent_name,
    ):
        problems.append(f"Use standard mode: headless minimal mode cannot run an approval-gated `{SHELL_FUNCTION}`.")
    return problems


def minimal_subagent_candidates(
    config: Config,
    runtime_paths: RuntimePaths,
    agent_names: Sequence[str],
    caller_identity: ToolExecutionIdentity | None,
) -> list[str]:
    """List agents to advertise as minimal subagents; a child that still cannot run fails with a recovery hint."""
    endpoint = headless_agent_cli_endpoint(caller_identity)
    if caller_identity is not None and caller_identity.channel != "matrix" and endpoint is None:
        return []
    tools = live_plugins(config, runtime_paths).tools
    candidates = []
    for name in agent_names:
        if (
            name not in config.agents
            or tool_may_require_approval(config, SHELL_FUNCTION, agent_name=name)
            or _effective_shell(config, name, tools) is None
        ):
            continue
        # Before a child session exists, only its agent name changes; credentials are scoped to the caller's identity.
        identity = replace(caller_identity, agent_name=name) if caller_identity is not None else None
        try:
            target = resolve_agent_execution(name, config, runtime_paths, execution_identity=identity).worker_target
        except ValueError:
            continue  # A private child may not have a valid requester scope to advertise.
        if not minimal_shell_problems(
            config,
            runtime_paths,
            name,
            worker_target=target,
            headless_base_url=endpoint.base_url if endpoint is not None else None,
            tools=tools,
        ):
            candidates.append(name)
    return candidates


def render_minimal_mode_problems(agent_name: str, problems: list[str], runtime_paths: RuntimePaths) -> str:
    """Render one operator-facing checklist with where deployment settings live."""
    lines = "\n".join(f"- {problem}" for problem in problems)
    return (
        f"Minimal mode is not available for `{agent_name}` yet:\n{lines}\n"
        f"Environment settings belong in `{runtime_paths.env_path}`; restart MindRoom after changing them.\n"
        f"Setup guide: {_SETUP_URL}"
    )
