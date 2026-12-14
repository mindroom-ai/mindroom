"""Self-config tool: lets an agent read and modify its own configuration."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import yaml
from pydantic import ValidationError

from mindroom.config.agent import AgentConfig
from mindroom.config.main import ConfigRuntimeValidationError, format_invalid_config_message
from mindroom.config.runtime import load_config_or_user_error
from mindroom.config.tool_aliases import canonical_tool_names
from mindroom.custom_tools.config_manager import (
    commit_authored_config,
    platform_administrator_error,
    preserve_tool_overrides,
    redaction_marker_error,
    validate_knowledge_bases,
)
from mindroom.tool_system.authoring import Toolkit
from mindroom.tool_system.plugins import config_plugins
from mindroom.tool_system.tool_function import ToolGate

if TYPE_CHECKING:
    from mindroom.constants import RuntimePaths
    from mindroom.tool_system.tool_function import ToolFunction

__all__ = ["SelfConfigTools"]

_SELF_CONFIG_BLOCKED_TOOLS = {"config_manager"}
_CONFIG_CHANGE_REJECTED_MESSAGE = "Changes were NOT applied."
_PLATFORM_ADMIN_REQUIRED_MESSAGE = (
    "Error: Reading or changing this agent's configuration requires an active platform administrator requester."
)


class SelfConfigTools(Toolkit):
    """Tools that let an agent read and modify its own configuration only."""

    offer_background_after = False

    def __init__(self, agent_name: str, runtime_paths: RuntimePaths) -> None:
        self.agent_name = agent_name
        self.runtime_paths = runtime_paths
        super().__init__(
            name="self_config",
            tools=[self.get_own_config, self.update_own_config],
        )

    def offered_function(self, function: ToolFunction) -> ToolFunction:
        """Require confirmation of every write and omit output redirection from config updates."""
        # A human confirms every write, even under tool_approval.default: auto_approve,
        # because the model issuing the call also reads untrusted content.
        if function.name == "update_own_config":
            return replace(function, gate=ToolGate.CONFIRM, offer_output_path=False)
        return function

    def get_own_config(self) -> str:
        """Get this agent's current redacted configuration as YAML.

        Requires a platform administrator requester.

        Returns:
            The agent's configuration formatted as YAML, or an error message.

        """
        config, load_error = load_config_or_user_error(
            self.runtime_paths,
            tolerate_plugin_load_errors=True,
        )
        if load_error:
            return load_error
        assert config is not None
        authorization_error = platform_administrator_error(config, _PLATFORM_ADMIN_REQUIRED_MESSAGE)
        if authorization_error is not None:
            return authorization_error

        agent_dict = config.redacted_authored_model_dump().get("agents", {}).get(self.agent_name)
        if agent_dict is None:
            return f"Error: Agent '{self.agent_name}' not found in configuration."

        yaml_str = yaml.dump(agent_dict, default_flow_style=False, sort_keys=False)
        return f"## Configuration for '{self.agent_name}':\n\n```yaml\n{yaml_str}```"

    def update_own_config(  # noqa: C901, PLR0912, PLR0911, PLR0915
        self,
        display_name: str | None = None,
        role: str | None = None,
        instructions: list[str] | None = None,
        tools: list[str] | None = None,
        model: str | None = None,
        rooms: list[str] | None = None,
        markdown: bool | None = None,
        knowledge_bases: list[str] | None = None,
        skills: list[str] | None = None,
        include_default_tools: bool | None = None,
        show_tool_calls: bool | None = None,
        thread_mode: Literal["thread", "room"] | None = None,
        num_history_runs: int | None = None,
        num_history_messages: int | None = None,
        max_tool_calls_from_history: int | None = None,
        context_files: list[str] | None = None,
    ) -> str:
        """Update this agent's own configuration. Only provided fields are changed.

        Args:
            display_name: Human-readable display name
            role: Description of the agent's purpose
            instructions: List of instructions for the agent
            tools: List of tool names to enable
            model: Model name to use
            rooms: List of room names to auto-join
            markdown: Whether your system prompt says your replies are shown as Markdown
            knowledge_bases: List of knowledge base IDs
            skills: List of skill names
            include_default_tools: Whether to merge defaults.tools
            show_tool_calls: Show tool call details inline in responses
            thread_mode: Conversation threading mode ("thread" or "room")
            num_history_runs: Number of prior runs to include as history
            num_history_messages: Max messages from history
            max_tool_calls_from_history: Max tool call messages replayed from history
            context_files: Workspace-relative file paths loaded into each freshly built agent instance

        Returns:
            Success message with changes or an error message.

        """
        config, load_error = load_config_or_user_error(
            self.runtime_paths,
            footer=_CONFIG_CHANGE_REJECTED_MESSAGE,
            tolerate_plugin_load_errors=True,
        )
        if load_error:
            return load_error
        assert config is not None

        authorization_error = platform_administrator_error(config, _PLATFORM_ADMIN_REQUIRED_MESSAGE)
        if authorization_error is not None:
            return f"{authorization_error}\n\n{_CONFIG_CHANGE_REJECTED_MESSAGE}"
        marker_error = redaction_marker_error(
            {"display_name": display_name, "role": role, "instructions": instructions},
        )
        if marker_error is not None:
            return marker_error

        if self.agent_name not in config.agents:
            return f"Error: Agent '{self.agent_name}' not found in configuration."

        # Validate tools against known tool metadata
        if tools is not None:
            tools = canonical_tool_names(tools)
            tool_metadata = config_plugins(config, self.runtime_paths).tools
            invalid_tools = [t for t in tools if t not in tool_metadata]
            if invalid_tools:
                return f"Error: Unknown tools: {', '.join(invalid_tools)}"
            blocked_tools = sorted({t for t in tools if t in _SELF_CONFIG_BLOCKED_TOOLS})
            if blocked_tools:
                return f"Error: Self-config cannot assign privileged tools: {', '.join(blocked_tools)}"

        # Block include_default_tools if defaults.tools contains privileged tools
        if include_default_tools is True:
            inherited_blocked = sorted({t for t in config.defaults.tool_names if t in _SELF_CONFIG_BLOCKED_TOOLS})
            if inherited_blocked:
                return (
                    f"Error: Cannot enable include_default_tools because defaults.tools "
                    f"contains privileged tools: {', '.join(inherited_blocked)}"
                )

        # Validate knowledge bases
        if knowledge_bases is not None:
            kb_error = validate_knowledge_bases(knowledge_bases, set(config.knowledge_bases))
            if kb_error:
                return kb_error

        agent = config.agents[self.agent_name]
        requested_updates: list[tuple[str, object]] = [
            ("display_name", display_name),
            ("role", role),
            ("instructions", instructions),
            ("tools", preserve_tool_overrides(agent.tools, tools) if tools is not None else None),
            ("model", model),
            ("rooms", rooms),
            ("markdown", markdown),
            ("knowledge_bases", knowledge_bases),
            ("skills", skills),
            ("include_default_tools", include_default_tools),
            ("show_tool_calls", show_tool_calls),
            ("thread_mode", thread_mode),
            ("num_history_runs", num_history_runs),
            ("num_history_messages", num_history_messages),
            ("max_tool_calls_from_history", max_tool_calls_from_history),
            ("context_files", context_files),
        ]
        non_null_updates = {field_name: value for field_name, value in requested_updates if value is not None}

        # Only the fields the entry already set, plus the requested ones, so saving does not spell out every default.
        candidate_agent_data = agent.model_dump(exclude_unset=True)
        candidate_agent_data.update(non_null_updates)

        try:
            validated_agent = AgentConfig.model_validate(candidate_agent_data)
        except ValidationError as e:
            return format_invalid_config_message(e, footer=_CONFIG_CHANGE_REJECTED_MESSAGE)

        current_values = agent.model_dump()
        validated_values = validated_agent.model_dump()
        updates: dict[str, str] = {}
        for field_name in non_null_updates:
            current_value = current_values[field_name]
            validated_value = validated_values[field_name]
            if validated_value == current_value:
                continue
            display = field_name.replace("_", " ").title()
            if field_name == "tools":
                formatted = ", ".join(validated_agent.tool_names) if validated_agent.tool_names else "(empty)"
            elif isinstance(validated_value, list):
                formatted = ", ".join(str(v) for v in validated_value) if validated_value else "(empty)"
            else:
                formatted = str(validated_value)
            updates[display] = formatted

        if not updates:
            return "No changes made. All provided values match the current configuration."

        config.agents[self.agent_name] = validated_agent
        try:
            commit_authored_config(config, self.runtime_paths)
        except (ValidationError, ConfigRuntimeValidationError) as exc:
            return format_invalid_config_message(exc, footer=_CONFIG_CHANGE_REJECTED_MESSAGE)
        except Exception as e:
            return f"Error saving configuration: {e}"

        changes = "\n".join(f"- {name} -> {new}" for name, new in updates.items())
        return f"Successfully updated own configuration:\n\n{changes}"
