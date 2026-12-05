"""Native Matrix room introspection tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.matrix_room import MatrixRoomTools

__all__ = ["matrix_room_tools"]


@register_tool_with_metadata(
    name="matrix_room",
    file_access=ToolFileAccess.NONE,
    display_name="Matrix Room",
    description="Discover available agents and view Matrix room details, members, and conversation threads",
    category=ToolCategory.COMMUNICATION,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    requires_room_context=True,
    icon="LayoutList",
    icon_color="text-blue-500",
    docs_url="https://docs.mindroom.chat/tools/matrix-and-attachments/#matrix_room",
    function_names=("matrix_room",),
)
def matrix_room_tools() -> type[MatrixRoomTools]:
    """Return native Matrix room introspection tools."""
    from mindroom.custom_tools.matrix_room import MatrixRoomTools

    return MatrixRoomTools
