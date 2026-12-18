"""Resolve whether an agent's browser toolkit provides a worker computer."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.computer_provider import (
    ComputerProviderUnavailable,
    resolve_computer_browser_provider,
    worker_computer_enabled_for_agent,
)
from mindroom.worker_computer.sessions import ComputerError

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.registry import ToolRegistry

__all__ = ["computer_browser_provider", "worker_computer_provider"]


def computer_browser_provider(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    tools: ToolRegistry | None = None,
) -> str:
    """Return the one browser tool that gives this agent a worker computer, or raise the API's error."""
    provider = resolve_computer_browser_provider(agent_name, config, runtime_paths, tools=tools)
    if isinstance(provider, ComputerProviderUnavailable):
        status = 409 if provider is ComputerProviderUnavailable.BROWSER_SCOPE else 503
        raise ComputerError(status, provider.value)
    return provider


def worker_computer_provider(
    agent_name: str,
    config: Config,
    runtime_paths: RuntimePaths,
    *,
    tools: ToolRegistry | None = None,
) -> str | None:
    """Return the browser tool that gives this agent a worker computer, or None when it has none."""
    if not worker_computer_enabled_for_agent(agent_name, config, runtime_paths):
        return None
    try:
        return computer_browser_provider(agent_name, config, runtime_paths, tools=tools)
    except ComputerError:
        return None
