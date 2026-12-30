"""MindRoom Chat UI action tool registration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import (
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolManagedInitArg,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.chat_ui import ChatUITools

__all__ = ["chat_ui_tools"]


@register_tool_with_metadata(
    name="chat_ui",
    file_access=ToolFileAccess.AGENT,
    display_name="Chat UI",
    description=(
        "Look here before explaining how MindRoom Chat works; "
        "open destinations (Computer/Members panels, Settings, Connections) or show canvases."
    ),
    category=ToolCategory.COMMUNICATION,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    config_fields=[
        bool_config_field(
            "enable_show_canvas",
            "Enable Show Canvas",
            default=False,
            description="Let the agent show interactive web pages in the Canvas panel. "
            "MindRoom Chat shows them unless its deployment turns canvases off (mindroom.canvas.enabled).",
        ),
        bool_config_field(
            "enable_canvas_libraries",
            "Enable Canvas Libraries",
            default=False,
            description="Tell the agent its canvas pages may load libraries from https://cdn.jsdelivr.net/npm/. "
            "Needs enable_show_canvas, and MindRoom Chat must also allow them (mindroom.canvas.libraries).",
        ),
        bool_config_field(
            "enable_canvas_remote_assets",
            "Enable Canvas Remote Assets",
            default=False,
            description="Tell the agent its canvas pages may load images, styles, fonts, media and scripts from any https: address. "
            "Needs enable_show_canvas, and MindRoom Chat must also allow them (mindroom.canvas.remoteAssets).",
        ),
    ],
    requires_primary_runtime=True,
    requires_room_context=True,
    icon="PanelsTopLeft",
    icon_color="text-violet-500",
    docs_url="https://docs.mindroom.chat/tools/chat-ui/",
    function_names=("find_ui", "open_ui", "show_canvas", "read_canvas_state"),
    # LEGACY_COMPAT: Refuse config that still relies on the retired navigation functions.
    # Legacy format: chat_ui filters or approval rules naming open_settings or open_panel.
    # Last legacy release: v2026.12.720 shipped both functions; open_ui replaces them.
    # Handling: refuse retired filter names and approval rules that would decide open_ui differently.
    # Coverage: tests/test_dynamic_toolkits.py::test_retired_chat_ui_filter_names_require_open_ui and
    # tests/test_dynamic_toolkits.py::test_retired_chat_ui_approval_requires_equivalent_open_ui_policy.
    retired_functions={"open_settings": "open_ui", "open_panel": "open_ui"},
    managed_init_args=(ToolManagedInitArg.TOOL_OUTPUT_WORKSPACE_ROOT, ToolManagedInitArg.FILE_ACCESS),
)
def chat_ui_tools() -> type[ChatUITools]:
    """Return bounded MindRoom Chat UI action tools."""
    from mindroom.custom_tools.chat_ui import ChatUITools

    return ChatUITools
