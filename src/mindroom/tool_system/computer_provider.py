"""Computer eligibility from effective tool placement, independent of the viewer and its API."""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

from mindroom.config.worker_backend import worker_backend_kind
from mindroom.runtime_env_policy import WORKER_COMPUTER_ENABLED_ENV
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.plugins import config_plugins

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.registry import ToolRegistry

__all__ = ["ComputerProviderUnavailable", "resolve_computer_browser_provider", "worker_computer_enabled_for_agent"]


class ComputerProviderUnavailable(Enum):
    """Why the agent's tools cannot provide a paired Computer."""

    DEDICATED_BACKEND = "Computer requires a dedicated Docker or Kubernetes worker backend."
    BROWSER_SCOPE = "Computer requires exactly one browser provider and explicit user_agent worker scope."
    WORKER_ROUTING = "Computer requires browser tools routed to the worker."


def worker_computer_enabled_for_agent(agent_name: str, config: Config, runtime_paths: RuntimePaths) -> bool:
    """Check whether Computer discovery is enabled for a configured agent."""
    return agent_name in config.agents and runtime_paths.env_flag(WORKER_COMPUTER_ENABLED_ENV)


def resolve_computer_browser_provider(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    tools: ToolRegistry | None = None,
) -> str | ComputerProviderUnavailable:
    """Resolve the paired browser toolkit, or explain why this agent cannot provide one."""
    if not worker_backend_kind(runtime_paths).dedicated:
        return ComputerProviderUnavailable.DEDICATED_BACKEND
    providers = [
        provider
        for provider in ("browser", "browser_mcp")
        if config.agent_has_tool_at_execution_scope(agent_name, provider, "user_agent")
    ]
    if len(providers) != 1:
        return ComputerProviderUnavailable.BROWSER_SCOPE
    provider = providers[0]

    # Match normal toolkit placement.
    if tools is None:
        tools = config_plugins(config, runtime_paths).tools
    if not resolve_agent_tools(config, agent_name, tools).ordinary_tool_route(
        provider,
        tool_placement(runtime_paths, tools),
    ):
        return ComputerProviderUnavailable.WORKER_ROUTING
    return provider
