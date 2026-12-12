"""Registration for the native room-files toolkit."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.room_files import RoomFilesTools

__all__ = ["room_files_tools"]


@register_tool_with_metadata(
    name="room_files",
    file_access=ToolFileAccess.NONE,
    display_name="Room Files",
    description="Read and manage versioned files shared by the current room",
    category=ToolCategory.PRODUCTIVITY,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    requires_primary_runtime=True,
    requires_room_context=True,
    icon="FolderOpen",
    icon_color="text-blue-500",
    docs_url="https://docs.mindroom.chat/tools/matrix-and-attachments/",
    function_names=(
        "list_room_files",
        "read_room_file",
        "write_room_file",
        "move_room_file",
        "delete_room_file",
        "list_room_file_versions",
        "restore_room_file_version",
    ),
)
def room_files_tools() -> type[RoomFilesTools]:
    """Return the toolkit for versioned files in the current room."""
    from mindroom.custom_tools.room_files import RoomFilesTools

    return RoomFilesTools
