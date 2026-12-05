"""MindRoom update-awareness tool registration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolManagedInitArg, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.update_awareness import UpdateAwarenessTools

__all__ = ["update_awareness_tools"]


@register_tool_with_metadata(
    name="update_awareness",
    file_access=ToolFileAccess.NONE,
    display_name="MindRoom Update Awareness",
    description=(
        "Report installed and daily-cached latest MindRoom versions; "
        "adds a prompt notice when an update is available or uncertain"
    ),
    category=ToolCategory.INFORMATION,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    icon="RefreshCw",
    icon_color="text-cyan-500",
    docs_url="https://docs.mindroom.chat/tools/#mindroom-update-awareness",
    managed_init_args=(ToolManagedInitArg.RUNTIME_PATHS,),
    function_names=("get_mindroom_update_status",),
)
def update_awareness_tools() -> type[UpdateAwarenessTools]:
    """Return the MindRoom update-awareness toolkit."""
    from mindroom.custom_tools.update_awareness import UpdateAwarenessTools

    return UpdateAwarenessTools
