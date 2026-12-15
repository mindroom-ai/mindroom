"""Thread links tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.thread_links import ThreadLinksTools

__all__ = ["thread_links_tools"]


@register_tool_with_metadata(
    name="thread_links",
    file_access=ToolFileAccess.NONE,
    display_name="Thread Links",
    description="List thread links and their jump points, or link and unlink threads.",
    category=ToolCategory.COMMUNICATION,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    icon="Link",
    icon_color="text-emerald-500",
    docs_url="https://docs.mindroom.chat/tools/matrix-and-attachments/#thread_links",
    function_names=("thread_links",),
    action_scoped_grants=("thread_links",),
    requires_room_context=True,
)
def thread_links_tools() -> type[ThreadLinksTools]:
    """Return Matrix thread linking tools."""
    from mindroom.custom_tools.thread_links import ThreadLinksTools

    return ThreadLinksTools
