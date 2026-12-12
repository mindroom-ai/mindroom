"""Native Matrix polls tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.polls import PollsTools

__all__ = ["polls_tools"]


@register_tool_with_metadata(
    name="polls",
    display_name="Matrix Polls",
    description="Create, read, edit, and close native Matrix polls",
    category=ToolCategory.COMMUNICATION,
    file_access=ToolFileAccess.NONE,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    icon="FaChartBar",
    docs_url="https://docs.mindroom.chat/tools/matrix-and-attachments/#tool-runtime-context",
    requires_room_context=True,
    function_names=("polls",),
)
def polls_tools() -> type[PollsTools]:
    """Return the native Matrix polls toolkit."""
    from mindroom.custom_tools.polls import PollsTools

    return PollsTools
