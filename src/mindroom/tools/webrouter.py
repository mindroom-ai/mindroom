"""WebRouter tool configuration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from mindroom.tool_system.declarations import (
    ConfigField,
    SetupType,
    ToolCategory,
    ToolFileAccess,
    ToolStatus,
    bool_config_field,
)
from mindroom.tool_system.registration import register_tool_with_metadata

if TYPE_CHECKING:
    from mindroom.custom_tools.webrouter import WebRouterTools

__all__ = ["webrouter_tools"]


@register_tool_with_metadata(
    name="webrouter",
    file_access=ToolFileAccess.NONE,
    display_name="WebRouter",
    description="Web search across several providers, without an API key by default",
    category=ToolCategory.RESEARCH,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    icon="FaSearch",
    icon_color="text-blue-600",
    config_fields=[
        ConfigField(
            name="fixed_max_results",
            label="Fixed Max Results",
            type="number",
            required=False,
            default=None,
        ),
        ConfigField(
            name="timeout",
            label="Timeout",
            type="number",
            required=False,
            default=30,
        ),
        bool_config_field("use_environment_keys", "Use Environment Keys", default=False),
    ],
    dependencies=["webrouter"],
    docs_url="https://docs.mindroom.chat/tools/web-search/#webrouter",
    function_names=("webrouter_search",),
)
def webrouter_tools() -> type[WebRouterTools]:
    """Return WebRouter tools for web search."""
    from mindroom.custom_tools.webrouter import WebRouterTools

    return WebRouterTools
