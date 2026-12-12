"""Register the native private sharing toolkit."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.sharing import SharingTools

__all__ = ["sharing_tools"]


@register_tool_with_metadata(
    name="sharing",
    file_access=ToolFileAccess.NONE,
    display_name="Sharing",
    description="Stage private share drafts and manage standing sharing rules",
    docs_url="https://docs.mindroom.chat/tools/matrix-and-attachments/",
    category=ToolCategory.COMMUNICATION,
    requires_primary_runtime=True,
    requires_room_context=True,
    icon="Share2",
    icon_color="text-cyan-500",
    function_names=("sharing_read", "sharing_write"),
    action_scoped_grants=("sharing_read", "sharing_write"),
)
def sharing_tools() -> type[SharingTools]:
    """Return the private sharing toolkit."""
    from mindroom.custom_tools.sharing import SharingTools

    return SharingTools
