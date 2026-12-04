"""Shared directories tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolManagedInitArg, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.shared_directories import SharedDirectoryTools

__all__ = ["shared_directories_tools"]


@register_tool_with_metadata(
    name="shared_directories",
    file_access=ToolFileAccess.NONE,
    display_name="Shared Directories",
    description="Create directories that other agents can read from their own workers",
    category=ToolCategory.PRODUCTIVITY,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    requires_primary_runtime=True,
    requires_room_context=True,
    managed_init_args=(ToolManagedInitArg.AGENT_NAME,),
    icon="FolderOpen",
    icon_color="text-amber-500",
    docs_url="https://docs.mindroom.chat/tools/execution-and-coding/#shared_directories",
    function_names=("shared_directories_read", "shared_directories_write"),
    action_scoped_grants=("shared_directories_write",),
)
def shared_directories_tools() -> type[SharedDirectoryTools]:
    """Return the tools that share directories between agents."""
    from mindroom.custom_tools.shared_directories import SharedDirectoryTools

    return SharedDirectoryTools
