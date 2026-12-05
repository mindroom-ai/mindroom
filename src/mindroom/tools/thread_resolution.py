"""Thread resolution tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.thread_resolution import ThreadResolutionTools

__all__ = ["thread_resolution_tools"]


@register_tool_with_metadata(
    name="thread_resolution",
    file_access=ToolFileAccess.NONE,
    display_name="Thread Resolution",
    description="Mark conversation threads as resolved or reopen them",
    category=ToolCategory.COMMUNICATION,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    icon="CircleCheckBig",
    icon_color="text-emerald-500",
    docs_url="https://docs.mindroom.chat/tools/matrix-and-attachments/#thread_resolution",
    function_names=("thread_resolution",),
    action_scoped_grants=("thread_resolution",),
    requires_room_context=True,
)
def thread_resolution_tools() -> type[ThreadResolutionTools]:
    """Return explicit Matrix thread lifecycle tools."""
    from mindroom.custom_tools.thread_resolution import ThreadResolutionTools

    return ThreadResolutionTools
