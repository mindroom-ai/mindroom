"""Automatio tool configuration."""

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
    from mindroom.custom_tools.automatio import AutomatioTools

__all__ = ["automatio_tools"]


@register_tool_with_metadata(
    name="automatio",
    file_access=ToolFileAccess.NONE,
    display_name="Automatio",
    description="Web search and page reading",
    category=ToolCategory.RESEARCH,
    status=ToolStatus.REQUIRES_CONFIG,
    setup_type=SetupType.API_KEY,
    icon="FaSearch",
    icon_color="text-blue-600",
    config_fields=[
        ConfigField(
            name="api_key",
            env=("AUTOMATIO_API_KEY",),
            label="API Key",
            type="password",
            required=False,
            default=None,
        ),
        ConfigField(
            name="country",
            label="Country",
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
            name="max_content_length",
            label="Max Content Length",
            type="number",
            required=False,
            default=20000,
        ),
        ConfigField(
            name="timeout",
            label="Timeout",
            type="number",
            required=False,
            default=60,
        ),
        bool_config_field("enable_search", "Enable Search"),
        bool_config_field("enable_read", "Enable Read"),
        bool_config_field("all", "All", default=False),
    ],
    dependencies=["httpx"],
    docs_url="https://docs.mindroom.chat/tools/web-search/#automatio",
    function_names=("automatio",),
    action_scoped_grants=("automatio",),
    function_action_toggles={"automatio": ("enable_search", "enable_read")},
)
def automatio_tools() -> type[AutomatioTools]:
    """Return Automatio tools for web search and page reading."""
    from mindroom.custom_tools.automatio import AutomatioTools

    return AutomatioTools
