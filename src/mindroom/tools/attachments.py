"""Attachments toolkit registration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import (
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolManagedInitArg,
    ToolStatus,
)
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.attachments import AttachmentTools

__all__ = ["attachments_tools"]


@register_tool_with_metadata(
    name="attachments",
    display_name="Attachments",
    description="Find files attached to a conversation and make workspace files available as attachments",
    docs_url="https://docs.mindroom.chat/attachments/#the-attachments-tool",
    category=ToolCategory.PRODUCTIVITY,
    file_access=ToolFileAccess.AGENT,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    requires_primary_runtime=True,
    requires_room_context=True,
    icon="Paperclip",
    icon_color="text-teal-500",
    config_fields=[],
    dependencies=[],
    managed_init_args=(
        ToolManagedInitArg.RUNTIME_PATHS,
        ToolManagedInitArg.WORKER_TARGET,
        ToolManagedInitArg.RUNTIME_CONFIG,
        ToolManagedInitArg.TOOL_OUTPUT_WORKSPACE_ROOT,
        ToolManagedInitArg.WORKSPACE_IN_WORKER,
        ToolManagedInitArg.FILE_ACCESS,
    ),
    function_names=("attachment", "view_file"),
    action_scoped_grants=("attachment",),
)
def attachments_tools() -> type[AttachmentTools]:
    """Return attachments tools."""
    from mindroom.custom_tools.attachments import AttachmentTools

    return AttachmentTools
