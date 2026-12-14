"""Thread summary tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.thread_summary import ThreadSummaryTools

__all__ = ["register_thread_summary_tools"]


@register_tool_with_metadata(
    name="thread_summary",
    file_access=ToolFileAccess.NONE,
    display_name="Thread Summary",
    description="Write or update a summary of a conversation thread",
    category=ToolCategory.COMMUNICATION,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    requires_room_context=True,
    icon="MessageCircleMore",
    icon_color="text-cyan-500",
    docs_url="https://docs.mindroom.chat/tools/matrix-and-attachments/#thread_summary",
    function_names=("set_thread_summary",),
)
def register_thread_summary_tools() -> type[ThreadSummaryTools]:
    """Return Matrix thread summary tools."""
    from mindroom.custom_tools.thread_summary import ThreadSummaryTools

    return ThreadSummaryTools
