"""Usage statistics toolkit registration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import (
    SetupType,
    ToolCategory,
    ToolExecutionTarget,
    ToolFileAccess,
    ToolManagedInitArg,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.usage_stats import UsageStatsTools

__all__ = ["usage_stats_tools"]


@register_tool_with_metadata(
    name="usage_stats",
    file_access=ToolFileAccess.NONE,
    display_name="Usage Statistics",
    description="Inspect retained token usage without modifying session storage",
    docs_url="https://docs.mindroom.chat/usage/#usage_stats",
    category=ToolCategory.INFORMATION,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    requires_room_context=True,
    default_execution_target=ToolExecutionTarget.PRIMARY,
    requires_primary_runtime=True,
    icon="FaChartBar",
    icon_color="text-cyan-500",
    function_names=("usage_stats",),
    action_scoped_grants=("usage_stats",),
    managed_init_args=(ToolManagedInitArg.AGENT_NAME,),
    agent_override_fields=[
        bool_config_field("admin_scope", "Enable Admin Scope", default=False),
    ],
)
def usage_stats_tools() -> type[UsageStatsTools]:
    """Return retained usage statistics tools."""
    from mindroom.custom_tools.usage_stats import UsageStatsTools

    return UsageStatsTools
