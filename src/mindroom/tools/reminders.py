"""Native message reminder tool registration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.reminders import RemindersTools

__all__ = ["reminders_tools"]


@register_tool_with_metadata(
    name="reminders",
    file_access=ToolFileAccess.NONE,
    display_name="Reminders",
    description="Set private reminders for Matrix messages",
    category=ToolCategory.COMMUNICATION,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    icon="AlarmClock",
    docs_url="https://docs.mindroom.chat/tools/matrix-and-attachments/",
    function_names=("reminders",),
    action_scoped_grants=("reminders",),
    requires_room_context=True,
)
def reminders_tools() -> type[RemindersTools]:
    """Return the native reminders toolkit."""
    from mindroom.custom_tools.reminders import RemindersTools

    return RemindersTools
