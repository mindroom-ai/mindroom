"""SearchApi tool configuration."""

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
    from mindroom.custom_tools.searchapi import SearchApiTools

__all__ = ["searchapi_tools"]


@register_tool_with_metadata(
    name="searchapi",
    file_access=ToolFileAccess.NONE,
    display_name="SearchApi",
    description="Google web and Google News search results using the SearchApi API",
    category=ToolCategory.RESEARCH,
    status=ToolStatus.REQUIRES_CONFIG,
    setup_type=SetupType.API_KEY,
    icon="FaSearch",
    icon_color="text-blue-600",
    config_fields=[
        ConfigField(
            name="api_key",
            env=("SEARCHAPI_API_KEY",),
            label="API Key",
            type="password",
            required=False,
            default=None,
        ),
        ConfigField(
            name="location",
            label="Location",
            type="text",
            required=False,
            default=None,
        ),
        ConfigField(
            name="language",
            label="Language",
            type="text",
            required=False,
            default=None,
        ),
        ConfigField(
            name="num_results",
            label="Num Results",
            type="number",
            required=False,
            default=10,
        ),
        ConfigField(
            name="time_period",
            label="Time Period",
            type="text",
            required=False,
            default=None,
        ),
        bool_config_field("enable_search", "Enable Search"),
        bool_config_field("enable_search_news", "Enable Search News"),
        bool_config_field("all", "All", default=False),
        ConfigField(
            name="timeout",
            label="Timeout",
            type="number",
            required=False,
            default=30,
        ),
    ],
    dependencies=["httpx"],
    docs_url="https://docs.mindroom.chat/tools/web-search/#searchapi",
    function_names=("searchapi",),
    action_scoped_grants=("searchapi",),
    function_action_toggles={"searchapi": ("enable_search", "enable_search_news")},
)
def searchapi_tools() -> type[SearchApiTools]:
    """Return SearchApi tools for Google web and news search."""
    from mindroom.custom_tools.searchapi import SearchApiTools

    return SearchApiTools
