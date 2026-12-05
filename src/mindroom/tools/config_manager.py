"""Config Manager tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.approval_exemptions import register_tool_approval_exemption
from mindroom.tool_system.declarations import (
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolManagedInitArg,
    ToolStatus,
)
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.config_manager import ConfigManagerTools

__all__ = ["config_manager_tools"]


@register_tool_with_metadata(
    name="config_manager",
    file_access=ToolFileAccess.NONE,
    display_name="Config Manager",
    description="Inspect and control the full MindRoom configuration, including agents, plugins, and authorization",
    category=ToolCategory.DEVELOPMENT,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    requires_primary_runtime=True,
    icon="Settings",
    icon_color="text-purple-500",
    config_fields=[],
    managed_init_args=(ToolManagedInitArg.RUNTIME_PATHS,),
    dependencies=["pydantic", "pyyaml"],
    docs_url="https://docs.mindroom.chat/tools/agent-orchestration/#config_manager",
    function_names=("get_info", "manage_config", "manage_agent", "manage_team"),
)
def config_manager_tools() -> type[ConfigManagerTools]:
    """Return full configuration-management tools."""
    from mindroom.custom_tools.config_manager import ConfigManagerTools

    return ConfigManagerTools


# Inspection and validation only read configuration, so no tool_approval rule or default pauses them.
register_tool_approval_exemption("manage_config", lambda arguments, _: arguments.get("operation") == "inspect")
register_tool_approval_exemption("manage_agent", lambda arguments, _: arguments.get("operation") == "validate")
