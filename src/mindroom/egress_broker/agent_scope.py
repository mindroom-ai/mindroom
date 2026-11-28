"""Determine which agents use the egress broker and whose credentials they use."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from mindroom.constants import SHELL_EXECUTION_TOOL_NAMES
from mindroom.egress_broker.env import EGRESS_TOOL_NAME
from mindroom.runtime_env_policy import EGRESS_BROKER_ENV_BY_KEY
from mindroom.tool_system.agent_tools import resolve_agent_tools
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.plugins import config_plugins
from mindroom.workers.backend import WorkerBackendError

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet

    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.agent_tools import AgentTools

__all__ = ["EgressAgentScope", "broker_serves_primary_shell", "egress_agent_scope"]

type EgressAgentScope = Literal["user", "user_agent", "shared", "unscoped"]


def egress_agent_scope(config: Config, agent_name: str, runtime_paths: RuntimePaths) -> EgressAgentScope | None:
    """Return whose store an agent's egress services and keys live in, or None when it does not use the broker.

    An agent opts in by listing the `egress_credentials` tool, and its brokered traffic only comes from a command tool
    that gets the broker environment: `shell` or `code_execution`. Both must be among its resolved tools.
    The sandbox proxy adds the broker environment to worker-routed calls and the tool-call policy to shell calls
    in the primary. The store is one `user_agent` agent's own per requester, every `user` agent's
    of a requester, everyone's on a `shared` agent, or the global one all agents without a worker scope share
    (`unscoped`).
    The sandbox proxy, the tool-call policy, and both egress APIs decide here which agents use the broker.
    """
    if agent_name not in config.agents:
        return None
    # While the broker is off, the egress tool is unavailable, so no agent uses the broker.
    if not _uses_broker(_agent_tools(config, agent_name, runtime_paths), runtime_paths):
        return None
    execution_scope = config.resolve_agent(agent_name).policy.effective_execution_scope
    return "unscoped" if execution_scope is None else execution_scope


def broker_serves_primary_shell(
    config: Config,
    agent_name: str,
    runtime_paths: RuntimePaths,
    *,
    toolkit: str = "shell",
) -> bool:
    """Return whether the agent uses the broker and runs this execution toolkit in the primary."""
    if agent_name not in config.agents:
        return False
    return _primary_execution_uses_broker(_agent_tools(config, agent_name, runtime_paths), runtime_paths, {toolkit})


def _primary_execution_uses_broker(
    agent_tools: AgentTools,
    runtime_paths: RuntimePaths,
    toolkits: AbstractSet[str],
) -> bool:
    if EGRESS_TOOL_NAME not in agent_tools.tool_names:
        return False
    candidates = SHELL_EXECUTION_TOOL_NAMES.intersection(agent_tools.tool_names, toolkits)
    if not candidates:
        return False
    try:
        placement = tool_placement(runtime_paths, agent_tools.tools)
        return any(not agent_tools.runs_in_worker(name, placement) for name in candidates)
    except WorkerBackendError:
        # An unreadable worker backend never runs commands in the primary.
        return False


def _agent_tools(config: Config, agent_name: str, runtime_paths: RuntimePaths) -> AgentTools:
    return resolve_agent_tools(config, agent_name, config_plugins(config, runtime_paths).tools)


def _uses_broker(agent_tools: AgentTools, runtime_paths: RuntimePaths) -> bool:
    """The default broker has no worker-facing URL, so only primary execution tools can reach it."""
    if not runtime_paths.env_value(EGRESS_BROKER_ENV_BY_KEY["port"], default="").strip():
        return _primary_execution_uses_broker(agent_tools, runtime_paths, SHELL_EXECUTION_TOOL_NAMES)
    return EGRESS_TOOL_NAME in agent_tools.tool_names and bool(
        SHELL_EXECUTION_TOOL_NAMES.intersection(agent_tools.tool_names),
    )
