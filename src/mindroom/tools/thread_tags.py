"""Thread tags tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolManagedInitArg, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.thread_tags import ThreadTagsTools

__all__ = ["thread_tags_tools"]


@register_tool_with_metadata(
    name="thread_tags",
    file_access=ToolFileAccess.NONE,
    display_name="Thread Tags",
    description="Tag, untag, and list tags on conversation threads (actions: 'tag', 'untag', 'list')",
    category=ToolCategory.COMMUNICATION,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    icon="Tags",
    icon_color="text-emerald-500",
    docs_url="https://docs.mindroom.chat/tools/matrix-and-attachments/#thread_tags",
    function_names=("thread_tags",),
    action_scoped_grants=("thread_tags",),
    managed_init_args=(
        ToolManagedInitArg.RUNTIME_PATHS,
        ToolManagedInitArg.CURRENT_ROOM_ID,
    ),
    requires_room_context=True,
)
def thread_tags_tools() -> type[ThreadTagsTools]:
    """Return Matrix thread tagging tools."""
    from mindroom.custom_tools.thread_tags import ThreadTagsTools

    return ThreadTagsTools
