"""SDK 2.0.4 configuration and tool-inventory checks for an isolated Copilot session."""

from __future__ import annotations

from typing import TYPE_CHECKING

from copilot import Tool, ToolSet
from copilot.rpc import PermissionDecisionDeniedByRules, SessionUpdateOptionsParams, SessionUpdatePluginOptions

from mindroom.llm.errors import ProviderError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    from copilot import CopilotSession, CreateSessionOptions, SessionEvent, SessionInferenceOptions
    from copilot.session import PermissionInvocation, PermissionRequest

    from mindroom.llm.provider import ToolSpec
    from mindroom.providers.github_copilot.settings import GitHubCopilotEffort

__all__ = ["isolated_options", "verify_isolation"]

_OTHER_TOOLS = "GitHub Copilot did not expose exactly MindRoom's tools, so it got no request."


def _deny_all(_request: PermissionRequest, _invocation: PermissionInvocation) -> PermissionDecisionDeniedByRules:
    return PermissionDecisionDeniedByRules(rules=[])


def isolated_options(
    *,
    model: str,
    session_id: str,
    system: str,
    scratch: Path,
    tools: Sequence[ToolSpec],
    names: dict[str, str],
    reasoning_effort: GitHubCopilotEffort | None,
    on_event: Callable[[SessionEvent], None],
) -> CreateSessionOptions:
    """Opt out of host discovery, built-ins, and runtime state for every session."""
    by_name = {tool.name: tool for tool in tools}
    available = ToolSet()
    definitions = []
    for wire, original in names.items():
        tool = by_name[original]
        available.add_custom(wire)
        definition = Tool(
            name=wire,
            description=tool.description or "",
            parameters=dict(tool.parameters),
            handler=None,
            skip_permission=True,
            defer="never",
            overrides_built_in_tool=True,
        )
        definitions.append(definition)
    inference: SessionInferenceOptions = {"allow_multiple_tool_calls": True}
    if reasoning_effort is not None:
        inference["reasoning_effort"] = reasoning_effort
    return {
        "session_id": session_id,
        "model": model,
        "system_message": {"mode": "replace", "content": system},
        "working_directory": str(scratch / "cwd"),
        "config_directory": str(scratch / "config"),
        "enable_config_discovery": False,
        "tools": {
            "definitions": definitions,
            "available_tools": available if names else [],
            "excluded_tools": ToolSet().add_builtin("*").add_mcp("*"),
            "search": {"enabled": False},
            "large_output": {"enabled": False},
            "image_generation": {"enabled": False},
            "manage_schedule_enabled": False,
        },
        "permissions": {"on_request": _deny_all},
        "instructions": {"skip_custom_instructions": True, "on_demand_discovery": False, "directories": []},
        "skills": {"enabled": False, "included_builtin_skills": [], "directories": []},
        "agents": {"included_builtin_agents": [], "local_discovery_only": True, "definitions": [], "directories": []},
        "hooks": {"enable_repository_hooks": False, "directories": []},
        "git": {"enable_host_git_operations": False, "coauthor_enabled": False},
        "mcp": {"servers": {}, "oauth_token_storage": "in-memory", "enable_apps": False},
        "plugins": {"directories": []},
        "extensions": {"enabled": False},
        "extension_sources": {"user": False, "project": False, "plugins": False},
        "extension_paths": [],
        "state": {
            "memory": {"enabled": False},
            "infinite_sessions": {"enabled": False},
            "enable_cross_session_store": False,
            "skip_embedding_retrieval": True,
            "embedding_cache_storage": "in-memory",
        },
        "filesystem": {"additional_directories": [], "track_file_changes": False},
        "github": {"telemetry_enabled": False, "interactive_user": False},
        "experiments": {"enable_experimental_mode": False},
        "events": {
            "streaming": True,
            "include_sub_agent_streaming_events": False,
            "on_event": on_event,
        },
        "inference": inference,
    }


async def verify_isolation(session: CopilotSession, names: dict[str, str], provider: str) -> None:
    """Fail closed unless the runtime exposes exactly the offered local tools."""
    # An empty directory list does not remove globally installed plugins in coding-agent mode.
    patch = SessionUpdateOptionsParams(plugins=SessionUpdatePluginOptions(installed=[]))
    cleared = await session.rpc.options.update(patch)
    if not cleared.success or cleared.plugin_hook_count:
        raise ProviderError(_OTHER_TOOLS, provider=provider)
    await session.rpc.tools.initialize_and_validate()
    metadata = (await session.rpc.tools.get_current_metadata()).tools
    if (
        metadata is None
        or len(metadata) != len(names)
        or {tool.name for tool in metadata} != names.keys()
        or any(tool.mcp_server_name is not None or tool.defer_loading is True for tool in metadata)
    ):
        raise ProviderError(_OTHER_TOOLS, provider=provider)
