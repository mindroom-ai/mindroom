"""BaiduSearch tool configuration."""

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
    from mindroom.custom_tools.baidusearch import BaiduSearchTools

__all__ = ["baidusearch_tools"]


@register_tool_with_metadata(
    name="baidusearch",
    file_access=ToolFileAccess.NONE,
    display_name="Baidu Search",
    description="Search the web using Baidu search engine with Chinese language support",
    category=ToolCategory.RESEARCH,
    status=ToolStatus.AVAILABLE,
    setup_type=SetupType.NONE,
    icon="Search",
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
            name="fixed_language",
            label="Fixed Language",
            type="text",
            required=False,
            default=None,
        ),
        ConfigField(
            name="headers",
            label="Headers",
            type="password",
            required=False,
            default=None,
        ),
        ConfigField(
            name="proxy",
            label="Proxy",
            type="url",
            required=False,
            default=None,
        ),
        ConfigField(
            name="timeout",
            label="Timeout",
            type="number",
            required=False,
            default=10,
        ),
        bool_config_field("debug", "Debug", default=False),
        bool_config_field("enable_baidu_search", "Enable Baidu Search"),
        bool_config_field("all", "All", default=False),
    ],
    dependencies=["baidusearch", "pycountry"],
    docs_url="https://docs.mindroom.chat/tools/web-search/#baidusearch",
    function_names=("baidu_search",),
)
def baidusearch_tools() -> type[BaiduSearchTools]:
    """Return Baidu search tools for web search."""
    from mindroom.custom_tools.baidusearch import BaiduSearchTools

    return BaiduSearchTools
