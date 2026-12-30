"""Thread model switching tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import SetupType, ToolCategory, ToolFileAccess, ToolManagedInitArg, ToolStatus
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.thread_model import ThreadModelTools

__all__ = ["thread_model_tools"]


@register_tool_with_metadata(
    name="thread_model",
    file_access=ToolFileAccess.NONE,
    display_name="Thread Model",
    description="Choose which AI model responds in the current conversation thread",
    category=ToolCategory.PRODUCTIVITY,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    requires_room_context=True,
    icon="Cpu",
    icon_color="text-purple-500",
    docs_url="https://docs.mindroom.chat/configuration/models/#thread_model",
    managed_init_args=(ToolManagedInitArg.RUNTIME_CONFIG,),
    function_names=("thread_model",),
    action_scoped_grants=("thread_model",),
)
def thread_model_tools() -> type[ThreadModelTools]:
    """Return per-thread model switching tools."""
    from mindroom.custom_tools.thread_model import ThreadModelTools

    return ThreadModelTools
