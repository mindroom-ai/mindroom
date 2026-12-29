"""Personal status tool registration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.personal_status import PersonalStatusTools

__all__ = ["personal_status_tools"]


@register_tool_with_metadata(
    name="personal_status",
    file_access=ToolFileAccess.NONE,
    display_name="Personal Status",
    description="Set what a person is up to for a while, so all their agents know",
    category=ToolCategory.PRODUCTIVITY,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    icon="Clock",
    docs_url="https://docs.mindroom.chat/tools/matrix-and-attachments/#personal-status",
    function_names=("personal_status",),
    action_scoped_grants=("personal_status",),
    requires_room_context=True,
)
def personal_status_tools() -> type[PersonalStatusTools]:
    """Return the personal status toolkit."""
    from mindroom.custom_tools.personal_status import PersonalStatusTools

    return PersonalStatusTools
