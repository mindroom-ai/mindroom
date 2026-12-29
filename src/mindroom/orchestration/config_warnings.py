"""Startup and reload warnings about risky but allowed config choices.

See docs/architecture/security-posture.md for the trust model behind the file access check.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.ai_policy_audit import audit_ai_policy, has_ai_policy
from mindroom.config.judgment import DEFAULT_JUDGMENT
from mindroom.config.judgment_resolution import cold_cache_cheap_model_issue
from mindroom.logging_config import get_logger
from mindroom.orchestration.rooms import warn_about_foreign_homeserver_authorities
from mindroom.script_runs.manager import script_execution_uses_worker
from mindroom.tool_system.agent_tools import AgentTools
from mindroom.tool_system.declarations import unconfined_by_file_access
from mindroom.tool_system.placement import tool_placement
from mindroom.tool_system.plugins import config_plugins

if TYPE_CHECKING:
    from mindroom.config.main import Config
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.declarations import ToolMetadata

__all__ = ["warn_about_config_risks"]

logger = get_logger(__name__)


def warn_about_config_risks(config: Config, runtime_paths: RuntimePaths) -> None:
    """Log every risky-but-allowed choice in one loaded config."""
    warn_about_foreign_homeserver_authorities(config, runtime_paths)
    _warn_about_unconfined_primary_tools_next_to_worker_code_tools(config, runtime_paths)
    _warn_about_contacts_without_judgment(config)
    _warn_about_inherited_cold_cache_skips(config)
    if has_ai_policy(config):
        report = audit_ai_policy(config, control_state_root=runtime_paths.control_state_root)
        for level, finding in report["findings"]:
            (logger.warning if level == "warning" else logger.info)(finding)
    if "accept_invites" in config.router.model_fields_set:
        logger.warning("router.accept_invites is deprecated and ignored: the MindRoom owner account accepts no invites")


def _primary_tool_is_unconfined(
    name: str,
    metadata: ToolMetadata,
    file_access: str,
    *,
    scripts_run_in_primary: bool,
) -> bool:
    """Return whether a primary-process tool can reach files beyond the agent workspace."""
    if unconfined_by_file_access(metadata, file_access):
        return True
    # `script` itself reads only its workspace source, but the scripts it launches run here under local execution.
    return name == "script" and scripts_run_in_primary


def _warn_about_unconfined_primary_tools_next_to_worker_code_tools(config: Config, runtime_paths: RuntimePaths) -> None:
    """Log one warning per agent that isolates code tools in a worker while primary-process tools stay unconfined."""
    tools = config_plugins(config, runtime_paths).tools
    placement = tool_placement(runtime_paths, tools)
    # Only the explicit local execution modes run background scripts in the primary process.
    scripts_run_in_primary = not script_execution_uses_worker(runtime_paths, worker_backend_configured=True)
    for agent_name in config.agents:
        agent = config.resolve_agent(agent_name)
        agent_tools = AgentTools(config=config, facts=agent.tools, tools=tools)
        routes = {name: agent_tools.ordinary_tool_route(name, placement) for name in agent_tools.tool_names}
        worker_code_tools = sorted(
            name for name, route in routes.items() if route is True and tools.entries[name].executes_code
        )
        unconfined_primary_tools = sorted(
            name
            for name, route in routes.items()
            if route is False
            and _primary_tool_is_unconfined(
                name,
                tools.entries[name],
                agent.file_access,
                scripts_run_in_primary=scripts_run_in_primary,
            )
        )
        if worker_code_tools and unconfined_primary_tools:
            logger.warning(
                "Agent isolates code tools in a worker, but primary-process tools that are not confined "
                "by file_access can read runtime secrets",
                agent=agent_name,
                worker_code_tools=worker_code_tools,
                unconfined_primary_tools=unconfined_primary_tools,
            )


def _warn_about_contacts_without_judgment(config: Config) -> None:
    if DEFAULT_JUDGMENT in config.judgments:
        return
    for agent_name, agent in config.agents.items():
        contacts = agent.contacts
        if contacts is not None and contacts.rules and contacts.judgment is None:
            logger.warning(
                "Agent configures contact rules, but no automatic judgment checks outgoing contact messages; "
                "set judgment: disabled to silence this warning if intentional",
                agent=agent_name,
            )


def _warn_about_inherited_cold_cache_skips(config: Config) -> None:
    defaults = config.defaults
    if defaults.cold_cache is None or not defaults.cold_cache.enabled:
        return
    if defaults.cheap_model is None and all(agent.cheap_model is None for agent in config.agents.values()):
        logger.warning("defaults.cold_cache is inactive without a cheap_model")
        return
    for agent_name, agent in config.agents.items():
        if agent.cold_cache is not None:
            continue
        # Include a defaults.cheap_model that matches the reply model, which resolution.cheap_model filters out.
        cheap = agent.cheap_model or defaults.cheap_model
        if cheap is not None and (issue := cold_cache_cheap_model_issue(config, agent_name, cheap)) is not None:
            logger.warning("Agent cannot use inherited defaults.cold_cache", agent=agent_name, reason=issue)
