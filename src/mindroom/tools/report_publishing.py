"""Report Publishing tool metadata registration."""

from mindroom.tool_system.declarations import ToolCategory, ToolFileAccess, ToolMetadata
from mindroom.tool_system.registration import register_builtin_tool_metadata

__all__ = []

register_builtin_tool_metadata(
    ToolMetadata(
        name="report_publishing",
        file_access=ToolFileAccess.NONE,
        display_name="Report Publishing",
        description="Share reports through public links that you can revoke",
        docs_url="https://docs.mindroom.chat/tools/agent-orchestration/#report_publishing",
        category=ToolCategory.PRODUCTIVITY,
        requires_room_context=True,
        consumes_workspace_paths=True,
        icon="Share2",
        icon_color="text-emerald-500",
        config_fields=[],
        dependencies=[],
        function_names=(
            "publish_report",
            "revoke_public_report",
        ),
    ),
)
